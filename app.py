from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from werkzeug.utils import secure_filename
from transformers import BartForConditionalGeneration, BartTokenizer
from googletrans import Translator
import os
import docx
import pandas as pd
from PyPDF2 import PdfReader
import requests
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
from complaint_classifier import ComplaintClassifier

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load BART model and tokenizer for abstractive summarization
model_name = "facebook/bart-large-cnn"
model = BartForConditionalGeneration.from_pretrained(model_name)
tokenizer = BartTokenizer.from_pretrained(model_name)
translator = Translator()

# Initialize complaint classifier
complaint_classifier = ComplaintClassifier()

# Web scraping function
def scrape_website(url):
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')
        text = " ".join([p.get_text() for p in soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'])])
        return text
    except Exception as e:
        return f"Error scraping website: {str(e)}"

# Abstractive summarization using BART
def abstractive_summary(text, length="medium"):
    length_map = {"short": 50, "medium": 150, "long": 300, "very long": 500}
    max_length = length_map.get(length, 150)

    inputs = tokenizer([text], max_length=1024, return_tensors="pt", truncation=True)
    summary_ids = model.generate(inputs['input_ids'], max_length=max_length, min_length=50, num_beams=4, length_penalty=2.0)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    input_type = request.form.get('file_type')
    content = ""
    is_excel = False
    column_names = []
    file_name = None

    if input_type == 'text':
        content = request.form.get('text_area')
    elif input_type == 'document':
        files = request.files.getlist('file_input')
        for file in files:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
            file.save(file_path)
            if file.filename.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    content += f.read() + "\n"
            elif file.filename.endswith('.docx'):
                doc = docx.Document(file_path)
                content += "\n".join([para.text for para in doc.paragraphs]) + "\n"
            elif file.filename.endswith('.pdf'):
                reader = PdfReader(file_path)
                content += "\n".join([page.extract_text() for page in reader.pages]) + "\n"
    elif input_type == 'excel':
        files = request.files.getlist('file_input')
        for file in files:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
            file.save(file_path)
            if file.filename.endswith(('.xlsx', '.xls', '.csv')):
                is_excel = True
                df = pd.read_excel(file_path, engine='openpyxl') if file.filename.endswith(('.xlsx', '.xls')) else pd.read_csv(file_path)
                content += df.to_string() + "\n"
                column_names = df.columns.tolist()
                file_name = file.filename
    elif input_type == 'url':
        url = request.form.get('url_text')
        content = scrape_website(url)

    if is_excel:
        # Generate dataset summary
        summary = abstractive_summary(content, length="medium")
        return render_template('excel_summary.html', summary=summary, file_name=file_name)
    else:
        return render_template('non_excel_questions.html', input_type=input_type, content=content)

@app.route('/summarize', methods=['POST'])
def summarize():
    input_type = request.form.get('input_type')
    content = request.form.get('content')
    translate = request.form.get('translate')
    target_language = request.form.get('target_language')
    summary_length = request.form.get('summary_length')
    download_option = request.form.get('download_option')
    summarize_by_columns = request.form.get('summarize_by_columns')
    columns = request.form.get('columns')
    file_name = request.form.get('file_name')

    if input_type == 'excel' and summarize_by_columns == 'yes' and columns:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file_name))
        df = pd.read_excel(file_path, engine='openpyxl')
        selected_columns = [col.strip() for col in columns.split(',')]
        content = df[selected_columns].to_string()

    summary = abstractive_summary(content, length=summary_length)
    
    if translate == 'yes' and target_language:
        summary = translator.translate(summary, dest=target_language).text
    
    download_link = None
    if download_option == 'yes':
        summary_file_path = os.path.join(app.config['UPLOAD_FOLDER'], "summary.txt")
        with open(summary_file_path, "w", encoding="utf-8") as f:
            f.write(summary)
        download_link = "/download_summary"

    if input_type == 'excel':
        return render_template('excel_result.html', summary=summary, download_link=download_link)
    else:
        return render_template('non_excel_result.html', summary=summary, download_link=download_link)

@app.route('/classify', methods=['POST'])
def classify():
    file_name = request.form.get('file_name')
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file_name))
    df = pd.read_excel(file_path, engine='openpyxl') if file_name.endswith(('.xlsx', '.xls')) else pd.read_csv(file_path)

    # Ensure the dataframe has a 'complaint' column
    if 'complaint' not in df.columns:
        return render_template('error.html', message="Input file must contain a 'complaint' column")

    # Classify complaints using our classifier
    df = complaint_classifier.classify_complaints(df)
    
    # Generate department-specific CSV files
    complaint_classifier.save_department_data(df)

    # Generate Visualizations
    complaint_classifier.generate_visualizations(df)

    # Churn Prediction
    churn_reasons = complaint_classifier.churn_prediction_reasons(df)

    # Display the department counts
    dept_counts = df['Department'].value_counts().to_dict()

    # Check if complaints over time visualization exists
    complaints_over_time_exists = 'date_of_complaint' in df.columns

    return render_template('excel_result.html', 
                         dept_counts=dept_counts, 
                         churn_reasons=churn_reasons,
                         complaints_over_time_exists=complaints_over_time_exists,
                         message="File uploaded and processed successfully")

@app.route('/download_summary')
def download_summary():
    summary_file_path = os.path.join(app.config['UPLOAD_FOLDER'], "summary.txt")
    return send_file(summary_file_path, as_attachment=True, download_name="summary.txt")

@app.route('/static/<filename>')
def static_file(filename):
    return send_from_directory('static', filename)

@app.route('/download_department/<department>')
def download_department(department):
    filename = f"{department}_complaints.csv"
    return send_from_directory('static', filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)