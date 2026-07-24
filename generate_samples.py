import os

def create_simple_pdf(filename: str, title: str, content_lines: list):
    """
    Generate a clean standard PDF file without external heavy dependencies.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Escape parentheses in pdf text strings
    cleaned_lines = []
    for line in content_lines:
        escaped = line.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        cleaned_lines.append(escaped)

    # Build PDF object stream
    text_objects = []
    y_pos = 750
    text_objects.append(f"BT /F1 16 Tf 50 {y_pos} Td ({title}) Tj ET\n")
    y_pos -= 30

    for line in cleaned_lines:
        if line.startswith("###") or line.startswith("=="):
            y_pos -= 10
            text_objects.append(f"BT /F1 12 Tf 50 {y_pos} Td ({line}) Tj ET\n")
            y_pos -= 20
        elif line.strip() == "":
            y_pos -= 10
        else:
            # Wrap long lines roughly
            words = line.split(" ")
            current_line = ""
            for w in words:
                if len(current_line) + len(w) > 75:
                    text_objects.append(f"BT /F1 10 Tf 50 {y_pos} Td ({current_line}) Tj ET\n")
                    y_pos -= 15
                    current_line = w + " "
                else:
                    current_line += w + " "
            if current_line:
                text_objects.append(f"BT /F1 10 Tf 50 {y_pos} Td ({current_line.strip()}) Tj ET\n")
                y_pos -= 15
        
        if y_pos < 50:
            # Page overflow protection simplified
            y_pos = 750

    stream_content = "".join(text_objects)
    stream_len = len(stream_content.encode('latin-1'))

    pdf_body = f"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /Resources 4 0 R /MediaBox [0 0 612 792] /Contents 5 0 R >>
endobj
4 0 obj
<< /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >>
endobj
5 0 obj
<< /Length {stream_len} >>
stream
{stream_content}endstream
endobj
xref
0 6
0000000000 65535 f 
0000000010 00000 n 
0000000060 00000 n 
0000000117 00000 n 
0000000223 00000 n 
0000000312 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
{312 + stream_len + 40}
%%EOF"""

    with open(filename, "wb") as f:
        f.write(pdf_body.encode('latin-1', errors='replace'))

def generate_all_samples():
    print("Generating sample PDFs for instant testing...")

    # Sample Resume
    resume_path = os.path.join("assets", "sample_resume.pdf")
    create_simple_pdf(
        resume_path,
        "John Doe - Senior Software & AI Engineer Resume",
        [
            "Email: john.doe@example.com | Phone: +1-555-0199 | Location: San Francisco, CA",
            "LinkedIn: linkedin.com/in/johndoe | GitHub: github.com/johndoe",
            "",
            "=== EDUCATION ===",
            "B.S. in Computer Science - Stanford University (Graduated 2021)",
            "Coursework: Algorithms, Distributed Systems, Machine Learning, Database Systems",
            "",
            "=== TECHNICAL SKILLS ===",
            "Languages: Python, JavaScript, TypeScript, C++, SQL",
            "Frameworks & Tools: React, Streamlit, LangChain, PyTorch, Fast API, Docker, AWS",
            "Databases: PostgreSQL, Redis, FAISS, Vector Databases",
            "",
            "=== EXPERIENCE ===",
            "Software Engineer - TechCorp Solutions (2022 - Present)",
            "- Architected microservices with Python and FastAPI handling 10M+ daily requests.",
            "- Integrated RAG knowledge pipelines using LangChain and FAISS, reducing query latency by 40%.",
            "- Led team of 4 engineers in migrating monolithic app to Dockerized Kubernetes clusters.",
            "",
            "Associate Engineer - Innovate AI (2021 - 2022)",
            "- Built machine learning pipelines for sentiment analysis and NLP classification models.",
            "- Implemented automated CI/CD deployment workflows using GitHub Actions.",
            "",
            "=== PROJECTS ===",
            "AI Interview Prep Assistant: Built an autonomous agentic system using LangGraph and Groq.",
            "Smart RAG Document Search: Developed high-speed vector search engine over enterprise PDFs.",
            "",
            "=== CERTIFICATIONS ===",
            "AWS Certified Solutions Architect Associate",
            "TensorFlow Developer Certificate"
        ]
    )

    # STAR Method Guide
    star_path = os.path.join("assets", "knowledge_base", "STAR_Method_Guide.pdf")
    create_simple_pdf(
        star_path,
        "Mastering the STAR Method for Behavioral Interviews",
        [
            "=== INTRODUCTION TO STAR ===",
            "The STAR method is a structured technique of responding to behavioral interview questions.",
            "S - Situation: Set the scene and give necessary background details of your example.",
            "T - Task: Describe your specific responsibility and goal in that situation.",
            "A - Action: Explain exactly what steps YOU took to address the challenge.",
            "R - Result: Share the quantitative outcomes, deliverables, and lessons learned.",
            "",
            "=== KEY ADVICE FOR HIGHEST SCORES ===",
            "1. Focus 60% of your response time on the ACTION and RESULT sections.",
            "2. Always quantify results with percentages, time saved, or revenue generated.",
            "3. Use 'I' instead of 'We' to clearly highlight your personal ownership.",
            "4. Be prepared with 5 versatile stories covering leadership, conflict, and tight deadlines."
        ]
    )

    # Technical Interview Guide
    tech_path = os.path.join("assets", "knowledge_base", "Technical_Interview_Guide.pdf")
    create_simple_pdf(
        tech_path,
        "Technical & Systems Architecture Interview Playbook",
        [
            "=== CORE TECHNICAL EXPECTATIONS ===",
            "1. Data Structures & Algorithms: Array, Hash Maps, Trees, Graphs, Complexity (Big O).",
            "2. System Architecture: Microservices vs Monolith, Caching (Redis), Load Balancing.",
            "3. RAG & AI Systems: Vector Stores (FAISS/Chroma), Embeddings, Prompt Engineering.",
            "4. Clean Code: Modular architecture, solid error handling, type hinting, unit testing.",
            "",
            "=== HOW TO ANSWER SYSTEM DESIGN QUESTIONS ===",
            "Step 1: Clarify functional and non-functional requirements and scale expectations.",
            "Step 2: Define API contracts and high-level data models.",
            "Step 3: Draw main architectural blocks (Gateway, App Service, DB, Cache, Queue).",
            "Step 4: Deep dive into bottlenecks, SPOFs, scaling, and redundancy strategy."
        ]
    )

    # HR Interview Guide
    hr_path = os.path.join("assets", "knowledge_base", "HR_and_Behavioral_Guide.pdf")
    create_simple_pdf(
        hr_path,
        "HR Interview & Salary Negotiation Guide",
        [
            "=== HR INTERVIEW GOALS ===",
            "HR interviewers evaluate cultural alignment, motivation, communication, and stability.",
            "",
            "=== FREQUENT HR QUESTIONS ===",
            "1. 'Tell me about yourself': Focus 70% on relevant professional achievements.",
            "2. 'Why our company?': Mention specific projects, values, or tech stack of the employer.",
            "3. 'Handling conflict': Demonstrate empathy, active listening, and constructive outcome.",
            "4. 'Salary expectations': Provide research-backed market range rather than single rigid number."
        ]
    )

    print("Sample PDFs successfully created in assets/")

if __name__ == "__main__":
    generate_all_samples()
