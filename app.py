import streamlit as st
import yaml
import os
import json
import markdown
from openai import OpenAI
import google.generativeai as genai
from anthropic import Anthropic
import httpx

# Page config
st.set_page_config(page_title="AI Note Keeper", layout="wide", page_icon="📝")

# Load agents
with open("agents.yaml", "r") as f:
    AGENTS = yaml.safe_load(f)

# Flatten models for selection
MODEL_OPTIONS = {}
for provider, models in AGENTS.items():
    for name, config in models.items():
        display = f"{config['provider'].upper()}: {name}"
        MODEL_OPTIONS[display] = config

st.title("🧠 AI Note Keeper")
st.markdown("Paste any text and let multiple AIs enhance, analyze, and explore it.")

# Sidebar - API Keys & Settings
with st.sidebar:
    st.header("🔑 API Keys")
    openai_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    gemini_key = st.text_input("Google Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", ""))
    xai_key = st.text_input("xAI API Key", type="password", value=os.getenv("XAI_API_KEY", ""))
    anthropic_key = st.text_input("Anthropic API Key", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))

    st.header("🤖 Model & Settings")
    selected_display = st.selectbox("Choose Model", options=list(MODEL_OPTIONS.keys()))
    selected_config = MODEL_OPTIONS[selected_display]

    max_tokens = st.slider("Max Tokens", 100, 8192, 2048)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)

    system_prompt = st.text_area(
        "System Prompt (Optional)",
        value="You are an expert note-taking assistant. Be helpful, structured, and creative.",
        height=100
    )

# Main tabs
tab1, tab2 = st.tabs(["📝 AI Note Keeper", "⚙️ Raw Output"])

with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📥 Source Text")
        input_text = st.text_area("Paste your text here...", height=400, key="input_text")

    with col2:
        st.subheader("✨ AI Actions")
        action = st.radio(
            "Choose Action",
            ["AI Format (Reorganize)", "AI Keywords", "AI Entities", "AI Mindmap", "AI Chat"],
            horizontal=True
        )

        if "Keywords" in action:
            keyword_input = st.text_input("Keywords (comma-separated)", "AI, machine learning, python")
            color_pick = st.color_picker("Highlight Color", "#FF6B6B")

        if st.button("🚀 Execute", type="primary", use_container_width=True):
            if not input_text.strip():
                st.error("Please enter some text first.")
                return

            model = selected_config["model"]
            provider = selected_config["provider"]

            # Get API key
            api_key = {
                "openai": openai_key,
                "gemini": gemini_key,
                "xai": xai_key,
                "anthropic": anthropic_key,
            }[provider]

            if not api_key:
                st.error(f"Please provide {provider.upper()} API key in sidebar.")
                return

            with st.spinner(f"Running {model}..."):
                try:
                    client = None
                    if provider == "openai":
                        client = OpenAI(api_key=api_key)
                        response = client.chat.completions.create(
                            model=model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": f"Text: {input_text}\n\nTask: {action}\n"
                                 + (f"Keywords: {keyword_input}, Color: {color_pick}" if "Keywords" in action else "")
                                 + ("\nReturn only clean Markdown." if "Format" in action or "Entities" in action else "")
                                 + ("\nReturn valid JSON for mindmap with nodes and edges." if "Mindmap" in action else "")}
                            ],
                            max_tokens=max_tokens,
                            temperature=temperature
                        )
                        result = response.choices[0].message.content

                    elif provider == "gemini":
                        genai.configure(api_key=api_key)
                        gemini_model = genai.GenerativeModel(model)
                        prompt = f"{system_prompt}\n\nText: {input_text}\nTask: {action}"
                        if "Keywords" in action:
                            prompt += f"\nKeywords: {keyword_input}, Color: {color_pick}"
                        response = gemini_model.generate_content(prompt)
                        result = response.text

                    elif provider == "anthropic":
                        client = Anthropic(api_key=api_key)
                        prompt = f"{system_prompt}\n\nText: {input_text}\nTask: {action}"
                        if "Keywords" in action:
                            prompt += f"\nKeywords: {keyword_input}, Color: {color_pick}"
                        response = client.messages.create(
                            model=model,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            system=system_prompt,
                            messages=[{"role": "user", "content": prompt}]
                        )
                        result = response.content[0].text

                    elif provider == "xai":
                        client = httpx.Client()
                        response = client.post(
                            "https://api.x.ai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}"},
                            json={
                                "model": model,
                                "messages": [
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": f"Text: {input_text}\nTask: {action}"}
                                ],
                                "max_tokens": max_tokens,
                                "temperature": temperature
                            }
                        )
                        response.raise_for_status()
                        result = response.json()["choices"][0]["message"]["content"]

                    # Post-process
                    if "Mindmap" in action:
                        st.subheader("🗺️ Mindmap JSON (for NetworkX)")
                        st.json(result, expanded=False)
                        st.code(result, language="json")
                    elif "Entities" in action:
                        st.subheader("🧮 Top 20 Entities")
                        html = markdown.markdown(result)
                        st.markdown(html, unsafe_allow_html=True)
                    elif "Keywords" in action:
                        st.subheader("🔍 Keywords Highlighted")
                        highlighted = result
                        for kw in [k.strip() for k in keyword_input.split(",")]:
                            highlighted = highlighted.replace(
                                kw, f"<span style='background-color:{color_pick}; padding:2px 6px; border-radius:4px;'>{kw}</span>"
                            )
                        st.markdown(highlighted, unsafe_allow_html=True)
                    else:
                        st.subheader("📝 Result")
                        st.markdown(result)

                    # Always add 20 follow-up questions
                    st.markdown("### 💡 20 Follow-up Questions")
                    follow_up_prompt = f"Based on this note, generate exactly 20 deep, insightful follow-up questions:\n\n{input_text[:4000]}"
                    # Reuse same client logic (simplified)
                    try:
                        if provider == "openai":
                            q = client.chat.completions.create(
                                model=model,
                                messages=[{"role": "user", "content": follow_up_prompt}],
                                max_tokens=800
                            )
                            questions = q.choices[0].message.content
                        else:
                            questions = "Questions generation supported best with OpenAI/Gemini."
                        st.markdown(questions)
                    except:
                        st.info("Follow-up questions work best with OpenAI or Gemini.")

                except Exception as e:
                    st.error(f"Error: {str(e)}")

with tab2:
    st.code(st.session_state.get("last_raw", "No output yet"), language="markdown")
