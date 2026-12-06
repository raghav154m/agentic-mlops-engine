import os
import streamlit as st
import pandas as pd
from pathlib import Path

from workflow.graph import build_mlops_graph, initial_state

st.set_page_config(
    page_title="Autonomous Agentic MLOps Engine",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Autonomous Agentic MLOps Engine")
st.markdown(
    "An autonomous MLOps platform that profiles data, formulates transformation strategies, "
    "writes machine learning code, and self-heals runtime errors inside an isolated execution sandbox."
)

st.divider()

# Sidebar: Inputs & Configuration
st.sidebar.header("📁 Dataset Configuration")
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:
    os.makedirs("data", exist_ok=True)
    temp_path = os.path.join("data", uploaded_file.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    df = pd.read_csv(temp_path)
    
    st.sidebar.subheader("🎯 Target Selection")
    target_column = st.sidebar.selectbox("Select Target Column", options=list(df.columns))

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head(10), width='stretch')

    col1, col2 = st.columns([1, 4])
    with col1:
        run_btn = st.button("🚀 Run Autonomous Pipeline", type="primary", width='stretch')

    if run_btn:
        st.divider()
        st.subheader("⚙️ Autonomous State Machine Execution")
        
        status_container = st.status("Running agentic workflow...", expanded=True)
        
        with status_container:
            st.write("🔍 **Node 1: Profiler** — Extracting dataset statistics and missingness ratios...")
            st.write("🧠 **Node 2: Strategy Agent** — Formulating preprocessing and modeling plan...")
            st.write("💻 **Node 3: Coder Agent** — Synthesizing modular Python pipeline code...")
            st.write("⚙️ **Node 4: Sandbox Runner** — Executing pipeline in isolated subprocess...")
            st.write("🛠️ **Node 5: Self-Healing Debugger** — Active for runtime interception & auto-repair...")
            st.write("📦 **Node 6: Exporter** — Packaging model code and executive PDF report...")
            
            # Execute LangGraph Workflow
            app = build_mlops_graph()
            final_output = app.invoke(initial_state(temp_path, target_column))

        if final_output.get("execution_status"):
            run_dir = Path(final_output["run_dir"])
            metrics = final_output.get("metrics") or {}
            primary = metrics.get("primary_metric")

            if metrics.get("beats_baseline"):
                st.success("🎉 Pipeline trained, evaluated and beats the baseline.")
            else:
                st.warning("Pipeline ran, but the model does not beat the baseline. Treat these results with caution.")

            if primary:
                c1, c2, c3 = st.columns(3)
                c1.metric(f"Model {primary}", metrics["model"][primary],
                          delta=round(metrics["model"][primary] - metrics["baseline"][primary], 4))
                c2.metric(f"Baseline {primary}", metrics["baseline"][primary])
                c3.metric("Debugger retries", final_output.get("retry_count", 0))

            tab1, tab2, tab3 = st.tabs(["📄 Generated pipeline.py", "📈 Evaluation output", "📦 Downloads"])

            with tab1:
                st.code((run_dir / "pipeline.py").read_text(encoding="utf-8"), language="python")

            with tab2:
                st.text(final_output.get("stdout") or "No output.")
                if metrics:
                    st.json(metrics)

            with tab3:
                downloads = [
                    ("pipeline.py", "text/x-python"),
                    ("evaluate.py", "text/x-python"),
                    ("metrics.json", "application/json"),
                    ("model.joblib", "application/octet-stream"),
                    ("summary_report.pdf", "application/pdf"),
                ]
                cols = st.columns(len(downloads))
                for col, (name, mime) in zip(cols, downloads):
                    path = run_dir / name
                    if path.exists():
                        col.download_button(f"⬇️ {name}", data=path.read_bytes(), file_name=name,
                                            mime=mime, width='stretch')
        else:
            st.error(f"❌ Pipeline failed after {final_output.get('retry_count', 0)} debugger retries.")
            if final_output.get("stderr"):
                st.code(final_output.get("stderr"), language="bash")
else:
    st.info("👈 Upload a CSV file in the sidebar to begin.")