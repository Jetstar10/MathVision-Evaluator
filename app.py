import base64
import math
import re
import traceback
from io import BytesIO

import google.auth
import google.auth.transport.requests
import openai
import pandas as pd
import streamlit as st
from datasets import load_dataset
from PIL import Image


st.set_page_config(page_title="Gemma 4 MaaS MathVision Evaluator", layout="wide")


def ensure_pil_image(img_obj):
    if img_obj is None:
        raise ValueError("No image found in dataset row.")

    if isinstance(img_obj, Image.Image):
        return img_obj

    if isinstance(img_obj, dict):
        if "bytes" in img_obj and img_obj["bytes"] is not None:
            return Image.open(BytesIO(img_obj["bytes"]))
        if "path" in img_obj and img_obj["path"]:
            return Image.open(img_obj["path"])

    if isinstance(img_obj, (bytes, bytearray)):
        return Image.open(BytesIO(img_obj))

    raise TypeError(f"Unsupported image type: {type(img_obj)}")


def pil_to_data_url(pil_image: Image.Image) -> str:
    if pil_image.mode in ("RGBA", "P"):
        pil_image = pil_image.convert("RGB")

    buffer = BytesIO()
    pil_image.save(buffer, format="JPEG")
    img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{img_b64}"


def get_message_text(message) -> str:
    content = getattr(message, "content", None)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            item_type = getattr(item, "type", None)
            if item_type == "text":
                parts.append(getattr(item, "text", ""))
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "\n".join([p for p in parts if p]).strip()

    return str(message)


def format_question_with_options(question: str, options) -> str:
    if not options:
        return question

    lines = [question, "", "Options:"]
    for i, opt in enumerate(options):
        label = chr(ord("A") + i)
        lines.append(f"{label}. {opt}")
    return "\n".join(lines)


def call_gemma_maas(project_id: str, question: str, options, pil_image: Image.Image) -> str:
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh(google.auth.transport.requests.Request())

    client = openai.OpenAI(
        base_url=(
            f"https://aiplatform.googleapis.com/v1/projects/"
            f"{project_id}/locations/global/endpoints/openapi"
        ),
        api_key=credentials.token,
    )

    data_url = pil_to_data_url(pil_image)
    full_question = format_question_with_options(question, options)

    if options:
        answer_instruction = (
            "This may be a multiple-choice question.\n"
            "If it is multiple-choice, choose exactly one option.\n"
            "On the LAST line output exactly:\n"
            "FINAL_ANSWER: <single option letter or final value>\n"
        )
    else:
        answer_instruction = (
            "On the LAST line output exactly:\n"
            "FINAL_ANSWER: <your final answer>\n"
        )

    prompt = (
        "Solve this math problem from the image.\n"
        "Give a short explanation.\n"
        f"{answer_instruction}\n"
        f"Question:\n{full_question}"
    )

    response = client.chat.completions.create(
        model="google/gemma-4-26b-a4b-it-maas",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_url
                        },
                    },
                ],
            }
        ],
        temperature=0.1,
        max_tokens=512,
    )

    if not response.choices:
        return "No response choices returned."

    return get_message_text(response.choices[0].message)


def extract_final_answer(model_output: str) -> str:
    if not model_output:
        return ""

    patterns = [
        r"FINAL_ANSWER\s*:\s*(.+)",
        r"Final\s*Answer\s*:\s*(.+)",
        r"Answer\s*:\s*(.+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, model_output, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

    lines = [line.strip() for line in model_output.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def normalize_text(s: str) -> str:
    if s is None:
        return ""

    s = str(s).strip().lower()
    s = s.replace("°", "")
    s = s.replace("degrees", "")
    s = s.replace("degree", "")
    s = s.replace(",", "")
    s = s.replace("$", "")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r'^[\s\[\(\{"\']+|[\s\]\)\}"\'.]+$', "", s)
    return s.strip()


def maybe_to_float(s: str):
    if not s:
        return None
    candidate = normalize_text(s)
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", candidate):
        try:
            return float(candidate)
        except ValueError:
            return None
    return None


def normalize_mcq_letter(s: str) -> str:
    if not s:
        return ""
    s = normalize_text(s).upper()

    # Exact letter
    if re.fullmatch(r"[A-E]", s):
        return s

    # Match things like "A.", "(B)", "option C", "choice d"
    m = re.search(r"\b([A-E])\b", s)
    if m:
        return m.group(1)

    m = re.search(r"(option|choice)\s*([A-E])", s, flags=re.IGNORECASE)
    if m:
        return m.group(2).upper()

    return s


def compare_answers(predicted: str, gold: str, options=None):
    pred_norm = normalize_text(predicted)
    gold_norm = normalize_text(gold)

    # If this row has options, first try multiple-choice letter comparison
    if options:
        pred_letter = normalize_mcq_letter(predicted)
        gold_letter = normalize_mcq_letter(gold)
        if pred_letter == gold_letter:
            return True, "MCQ letter match", pred_letter, gold_letter

    if pred_norm == gold_norm:
        return True, "Exact normalized match", pred_norm, gold_norm

    pred_num = maybe_to_float(pred_norm)
    gold_num = maybe_to_float(gold_norm)
    if pred_num is not None and gold_num is not None:
        if math.isclose(pred_num, gold_num, rel_tol=1e-9, abs_tol=1e-9):
            return True, "Numeric match", pred_norm, gold_norm

    return False, "No match", pred_norm, gold_norm


st.title("Gemma 4 MaaS MathVision Evaluator")

with st.sidebar:
    st.header("Settings")
    project_id = st.text_input("Google Cloud Project ID", value="tinyequations")
    dataset_name = st.text_input("Dataset", value="MathLLMs/MathVision")
    split_name = st.selectbox("Split", ["testmini", "test"], index=0)
    num_samples = st.number_input("Number of rows to test", min_value=1, max_value=100, value=10, step=1)
    run_btn = st.button("Run Benchmark", type="primary")

st.write("App loaded successfully.")

if run_btn:
    try:
        results = []

        with st.spinner("Loading dataset..."):
            ds = load_dataset(dataset_name, split=split_name, streaming=True)

        progress = st.progress(0)
        status = st.empty()

        correct_count = 0
        tested_count = 0

        for i, row in enumerate(ds):
            if i >= num_samples:
                break

            status.write(f"Running sample {i + 1}/{num_samples}...")

            try:
                question = row.get("question", "")
                options = row.get("options", []) or []
                gt_answer = row.get("answer", "N/A")

                raw_img = row.get("decoded_image") or row.get("image")
                img = ensure_pil_image(raw_img)

                model_output = call_gemma_maas(project_id, question, options, img)
                predicted_answer = extract_final_answer(model_output)

                is_correct, match_reason, pred_norm, gold_norm = compare_answers(
                    predicted_answer, gt_answer, options
                )

                if is_correct:
                    correct_count += 1
                tested_count += 1

                results.append({
                    "index": i,
                    "question": question,
                    "options": " | ".join(map(str, options)) if options else "",
                    "gold_answer": str(gt_answer),
                    "predicted_answer": predicted_answer,
                    "correct": is_correct,
                    "match_reason": match_reason,
                    "normalized_prediction": pred_norm,
                    "normalized_gold": gold_norm,
                    "subject": row.get("subject", ""),
                    "level": row.get("level", ""),
                    "full_model_output": model_output,
                })

            except Exception as row_error:
                tested_count += 1
                results.append({
                    "index": i,
                    "question": row.get("question", ""),
                    "options": " | ".join(map(str, row.get("options", []) or [])),
                    "gold_answer": str(row.get("answer", "N/A")),
                    "predicted_answer": "",
                    "correct": False,
                    "match_reason": f"Error: {row_error}",
                    "normalized_prediction": "",
                    "normalized_gold": normalize_text(str(row.get("answer", "N/A"))),
                    "subject": row.get("subject", ""),
                    "level": row.get("level", ""),
                    "full_model_output": traceback.format_exc(),
                })

            progress.progress((i + 1) / num_samples)

        accuracy = (correct_count / tested_count) * 100 if tested_count > 0 else 0.0

        st.subheader("Benchmark Summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Tested", tested_count)
        c2.metric("Correct", correct_count)
        c3.metric("Accuracy", f"{accuracy:.2f}%")

        df = pd.DataFrame(results)

        st.subheader("Detailed Results")
        st.dataframe(
            df[[
                "index",
                "subject",
                "level",
                "question",
                "options",
                "gold_answer",
                "predicted_answer",
                "correct",
                "match_reason",
            ]],
            width="stretch"
        )

        with st.expander("See full outputs"):
            for row in results:
                st.markdown(f"### Sample {row['index']}")
                st.write(f"**Subject:** {row['subject']}")
                st.write(f"**Level:** {row['level']}")
                st.write(f"**Question:** {row['question']}")
                if row["options"]:
                    st.write(f"**Options:** {row['options']}")
                st.write(f"**Gold:** {row['gold_answer']}")
                st.write(f"**Predicted:** {row['predicted_answer']}")
                st.write(f"**Correct:** {row['correct']}")
                st.write(f"**Reason:** {row['match_reason']}")
                st.text_area(
                    f"Full model output {row['index']}",
                    row["full_model_output"],
                    height=180,
                    key=f"output_{row['index']}"
                )

        status.success("Benchmark complete.")

    except Exception as e:
        st.error(f"Error: {e}")
        st.code(traceback.format_exc())
