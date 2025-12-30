import streamlit as st
from langchain_google_genai import GoogleGenerativeAI
import os
from dotenv import load_dotenv
import zipfile
from pypdf import PdfReader
from docx import Document
import io
from pydantic import BaseModel
from typing import List
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
import pandas as pd  

st.set_page_config("HR resume analyser")
st.title("HR Resume Analysis AI")

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("gemini")

class LLMResponse(BaseModel):
    user_name: str
    summary: str
    experience: int
    projects: List[str]
    skills: List[str]

uploaded = st.file_uploader("Upload your ZIP file", type="zip")

all_results = []

if uploaded:
    with zipfile.ZipFile(uploaded, "r") as zip_ref:
        files = zip_ref.namelist()

        for file_name in files:
            resume_text = ""

            try:
                if file_name.endswith(".pdf"):
                    with zip_ref.open(file_name) as pdf_file:
                        pdf_bytes = io.BytesIO(pdf_file.read())
                        reader = PdfReader(pdf_bytes)
                        for page in reader.pages:
                            resume_text += page.extract_text() or ""

                elif file_name.endswith(".docx"):
                    with zip_ref.open(file_name) as docx_file:
                        doc_bytes = io.BytesIO(docx_file.read())
                        doc = Document(doc_bytes)
                        for para in doc.paragraphs:
                            resume_text += para.text + " "

                if resume_text.strip():
                    model = GoogleGenerativeAI(model="gemini-2.5-flash")

                    parser = PydanticOutputParser(
                        pydantic_object=LLMResponse
                    )

                    prompt_template = PromptTemplate(
                        template="""
                        You are an HR Assistant.
                        Analyze the following resume text and extract details strictly.

                        RESUME TEXT:
                        {text}

                        {format_instructions}
                        """,
                        input_variables=["text"],
                        partial_variables={
                            "format_instructions": parser.get_format_instructions()
                        },
                    )

                    chain = prompt_template | model | parser
                    output = chain.invoke({"text": resume_text})

                    data = output.model_dump()
                    data["projects"] = ", ".join(data["projects"])
                    data["skills"] = ", ".join(data["skills"])

                    all_results.append(data)

            except Exception as e:
                st.error(f"Error reading {file_name}: {e}")

    if all_results:
        df = pd.DataFrame(all_results)
        st.subheader("Analysis Result")
        st.dataframe(df)

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Result as CSV",
            data=csv_data,
            file_name="resume_analysis.csv",
            mime="text/csv",
        )
    else:
        st.warning("No valid resumes found in ZIP file")
