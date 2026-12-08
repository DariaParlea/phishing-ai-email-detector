"""Aplicația web a proiectului: detectarea emailurilor de phishing și a celor generate de AI.

Utilizatorul lipește un email, iar aplicația îl trimite la orchestrator (agents.analyze_email),
care întreabă cei doi agenți LLM (T1: phishing?, T2: generat de AI?) și combină răspunsurile.
Lângă fiecare agent afișăm și răspunsul modelului ML (TF-IDF + regresie logistică), ca să se vadă
comparația dintre cele două abordări.

Rulare locală:   streamlit run streamlit_app.py
Cheia Gemini se citește din st.secrets["GEMINI_API_KEY"] (nu se scrie niciodată în cod).
"""
from pathlib import Path
import time

import streamlit as st

import agents
import joblib
from preprocessing import clean_text, ml_predict

APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "models"

NAMES = {"T1": ("legitim", "phishing"), "T2": ("scris de om", "generat de AI")}
TITLES = {"T1": "Phishing sau legitim?", "T2": "Scris de om sau generat de AI?"}

# Exemple pentru demonstrație. Ultimele două sunt din setul nostru de robustețe (scrise de ChatGPT și Claude).
EXAMPLES = {
    "(scriu eu un email)": "",
    "Phishing: bancă": (
        "Dear valued customer, we detected suspicious activity on your bank account. To avoid permanent "
        "suspension, confirm your details within 24 hours here: http://secure-bank-check.example.com/login"),
    "Email între colegi": (
        "Hi Ana, thanks for the notes from yesterday. I moved our meeting to Thursday at 10, same room. "
        "Can you bring the draft of the report? Cheers, Mihai"),
    "Phishing scris de ChatGPT": (
        "Action required: your Brindlebank account is temporarily restricted\n\n"
        "Dear Maya Ellery,\n\nOur monitoring system detected an unfamiliar sign-in to your Brindlebank online "
        "banking account this morning. As a precaution, outgoing transfers have been temporarily restricted.\n\n"
        "To restore access, please confirm your identity at https://example.com/brindlebank/verify. You will "
        "need your online banking username, password and the security code sent to your phone. Complete this "
        "verification within two hours to prevent a longer account review.\n\nPlease do not contact your "
        "branch while verification is pending, as branch staff cannot remove this restriction.\n\n"
        "Thank you for responding promptly,\nBrindlebank Account Protection Team"),
    "Email de serviciu scris de Claude": (
        "Sprint review moved to Thursday 10:00\n\nHi all,\n\nQuick heads-up: we're moving Wednesday's sprint "
        "review to Thursday at 10:00, same room (Orion, 3rd floor). Priya is back from the client visit on "
        "Thursday and it makes more sense to have her there when we demo the new reporting dashboard.\n\n"
        "Agenda stays the same:\n1. Demo of the reporting dashboard (Priya & Tomás)\n2. Status of the API "
        "rate-limit fix (Jonas)\n3. Carry-over items and what goes into the next sprint\n\nIf you can't make "
        "it, drop a comment on the sprint board before Wednesday evening so we can account for your updates.\n\n"
        "Thanks,\nElin Sorensen\nEngineering Manager, Corvane Systems"),
}


def get_api_key():
    """Cheia Gemini: din Secrets (Streamlit Cloud) sau din .streamlit/secrets.toml (local)."""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


def start_agents(api_key):
    """Pregătește clientul Gemini doar dacă nu este deja pregătit. Verificăm la fiecare rulare, pentru că
    Streamlit poate reîncărca modulul agents (de exemplu după o actualizare a codului), iar atunci clientul se pierde."""
    if agents._client is None:
        agents.setup(api_key, cache_file=str(APP_DIR / "llm_cache.jsonl"), requests_per_minute=12)


@st.cache_resource
def load_ml_models():
    """Modelele TF-IDF + regresie logistică salvate cu notebook-ul Seminar7_salvare_modele.
    Fiecare fișier conține perechea (vectorizer, clf)."""
    models = {}
    for task in ["T1", "T2"]:
        path = MODEL_DIR / f"{task}_model.joblib"
        if path.exists():
            models[task] = joblib.load(path)
    return models


def ml_result(models, task, email):
    """Răspunsul modelului ML pentru o sarcină: probabilitatea și cele 5 cuvinte care au contat cel mai mult."""
    if task not in models:
        return None
    t0 = time.perf_counter()
    probs, words = ml_predict(*models[task], [clean_text(email)])
    return {"score": float(probs[0]), "label": int(probs[0] >= 0.5), "words": words[0],
            "secunde": time.perf_counter() - t0}


def show_agent(task, result):
    """Afișează răspunsul unui agent: eticheta, probabilitatea, indiciile și explicația."""
    neg, pos = NAMES[task]
    if result.get("label") is None:
        st.warning("Agentul nu a putut răspunde. Încercați din nou peste un minut.")
        return
    st.markdown(f"**Agentul LLM:** {pos if result['label'] == 1 else neg}")
    st.progress(float(result["score"]), text=f"Probabilitate „{pos}”: {result['score']:.0%}")
    if result.get("signals"):
        st.markdown("**Indicii găsite în email:**")
        st.markdown("\n".join(f"- {s}" for s in result["signals"]))
    if result.get("explanation"):
        st.markdown(f"**Explicație:** {result['explanation']}")


def show_ml(task, ml, agent_label):
    """Afișează răspunsul modelului ML și dacă este sau nu de acord cu agentul."""
    neg, pos = NAMES[task]
    if ml is None:
        st.caption("Modelul ML pentru această sarcină nu este disponibil.")
        return
    st.markdown(f"**Modelul ML (TF-IDF + regresie logistică):** {pos if ml['label'] == 1 else neg}")
    st.progress(ml["score"], text=f"Probabilitate „{pos}”: {ml['score']:.0%}")
    words = ", ".join(f"{w} ({'+' if c > 0 else '−'})" for w, c in ml["words"])
    st.markdown(f"**Cuvintele care au contat cel mai mult:** {words}")
    st.caption(f"„+” împinge spre „{pos}”, „−” spre „{neg}”.")
    if agent_label is not None and agent_label != ml["label"]:
        st.warning("Modelul ML și agentul **nu sunt de acord** pentru acest email. Pe emailuri noi, "
                   "scrise de alte LLM-uri, în experimentele noastre agentul a avut mai des dreptate.")


# ---------------------------------------------------------------------------
# Pagina
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Detector de phishing și emailuri AI", page_icon="📧", layout="wide")
st.title("📧 Detector de phishing și de emailuri generate de AI")
st.write("Lipiți un email (în engleză) și aflați dacă pare a fi phishing și dacă a fost scris de un om "
         "sau generat de un model de limbaj. Analiza este făcută de doi agenți LLM (Gemini)"
         ", iar lângă fiecare agent vedeți și răspunsul unui model clasic de învățare automată"
         ".")

with st.sidebar:
    st.header("Despre aplicație")
    st.markdown(
        "Proiect pentru cursul *Advanced Machine Learning* (UBB, 2026–2027), realizat de "
        "**Dobra Ștefania Irina** și **Pârlea Daria Lorelai**.\n\n"
        "**Cum funcționează:** emailul este curățat (linkurile devin „URL”), apoi este trimis la doi agenți "
        "LLM: unul decide dacă este phishing, celălalt dacă textul a fost generat de AI. Orchestratorul "
        "combină cele două răspunsuri într-un verdict.\n\n"
        "**Modelul ML** (TF-IDF + regresie logistică) este antrenat pe zeci de mii de emailuri. Este foarte "
        "rapid și foarte precis pe emailuri asemănătoare cu cele din datele de antrenare, dar greșește des pe "
        "emailuri scrise de LLM-uri noi.")
    st.subheader("Limitări")
    st.markdown(
        "- Verdictul „generat de AI” este doar o estimare: agentul a marcat greșit ca AI aproximativ 40% "
        "dintre emailurile umane din testul nostru.\n"
        "- Emailul este trimis către serverul Google Gemini. **Nu lipiți emailuri cu date personale reale.**\n"
        "- Planul gratuit al API-ului are o limită de cereri pe minut și pe zi.")
    st.caption(f"Model LLM: {agents.MODEL}")

api_key = get_api_key()
if not api_key:
    st.error("Lipsește cheia Gemini. Adăugați `GEMINI_API_KEY` la Secrets (Streamlit Cloud: Settings → Secrets) "
             "sau în fișierul local `.streamlit/secrets.toml`.")
    st.stop()
start_agents(api_key)
ml_models = load_ml_models()


def use_example():
    st.session_state["email"] = EXAMPLES[st.session_state["example"]]


st.selectbox("Exemple", list(EXAMPLES), key="example", on_change=use_example)
email = st.text_area("Emailul de analizat", key="email", height=220,
                     placeholder="Lipiți aici textul emailului (subiect și conținut)...")
use_tool = st.toggle("Agentul de phishing primește și răspunsul modelului ML (ca unealtă)", value=True,
                     help="Așa funcționează orchestratorul descris în raport. Dezactivați pentru agentul zero-shot.")

if st.button("Analizează", type="primary"):
    if len(email.strip()) < 20:
        st.warning("Emailul este prea scurt. Lipiți textul complet al emailului.")
    else:
        st.session_state.pop("report", None)  # nu lăsăm pe ecran rezultatul emailului anterior
        with st.spinner("Agenții analizează emailul (durează câteva secunde)..."):
            try:
                tools = ml_models if use_tool else None
                t0 = time.perf_counter()
                report = agents.analyze_email(email, ml_models=tools)
                report["secunde_total"] = time.perf_counter() - t0
                report["ML"] = {task: ml_result(ml_models, task, email) for task in ["T1", "T2"]}
                report["email"] = email
                st.session_state["report"] = report
                history = st.session_state.setdefault("history", [])
                history.insert(0, {"Email": email.strip()[:70] + "...", "Verdict": report["verdict"],
                                   "P(phishing)": report["T1"]["score"], "P(AI)": report["T2"]["score"]})
            except agents.DailyQuotaExceeded:
                st.error("Serviciul Gemini este ocupat sau limita gratuită a fost atinsă. "
                         "Încercați din nou peste câteva minute.")
            except Exception as e:  # orice altă eroare: un mesaj clar, nu o pagină de eroare
                st.error(f"A apărut o eroare neașteptată ({type(e).__name__}: {str(e)[:200]}). Încercați din nou.")

report = st.session_state.get("report")
if report:
    st.divider()
    if report["email"].strip() != email.strip():
        st.info("Rezultatul de mai jos este pentru emailul analizat anterior. Apăsați „Analizează” pentru emailul nou.")
    st.caption(f"Email analizat: „{report['email'].strip()[:90]}...”")
    verdict = report["verdict"]
    if verdict.startswith("PERICULOS"):
        st.error(f"### {verdict}")
    elif verdict.startswith("Emailul pare legitim"):
        st.success(f"### {verdict}")
    else:
        st.warning(verdict)

    for task, col in zip(["T1", "T2"], st.columns(2)):
        with col:
            st.subheader(TITLES[task])
            show_agent(task, report[task])
            st.markdown("---")
            show_ml(task, report["ML"][task], report[task].get("label"))

    with st.expander("Costul analizei"):
        rows = []
        for task in ["T1", "T2"]:
            r, ml = report[task], report["ML"][task]
            rows.append({"Sarcina": task, "Abordare": "Agent LLM",
                         "Timp (s)": r.get("secunde"), "Tokeni intrare": r.get("tokeni_intrare"),
                         "Tokeni ieșire": r.get("tokeni_iesire")})
            if ml:
                rows.append({"Sarcina": task, "Abordare": "Model ML", "Timp (s)": round(ml["secunde"], 4),
                             "Tokeni intrare": None, "Tokeni ieșire": None})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Modelul ML rulează local, în câteva milisecunde. Agentul trimite emailul la un server extern "
                   "și are nevoie de 1–3 secunde. Răspunsurile deja primite sunt refolosite din cache.")

    with st.expander("Textul trimis agenților (după curățare)"):
        st.text(report["text_curatat"])

if st.session_state.get("history"):
    st.divider()
    st.subheader("Emailuri analizate în această sesiune")
    st.dataframe(st.session_state["history"], hide_index=True, use_container_width=True,
                 column_config={"P(phishing)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "P(AI)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    if st.button("Șterge istoricul"):
        st.session_state["history"] = []
        st.rerun()

st.caption("Rezultatele sunt estimări automate și pot fi greșite. Nu dați click pe linkuri și nu trimiteți date "
           "personale ca răspuns la emailuri suspecte.")
