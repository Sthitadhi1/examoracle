"""Creates SAMPLE past question papers in papers/ (dbms_2020.pdf ... dbms_2024.pdf) to test Step 3.
They are invented for testing. Replace them with your university's real papers, named like dbms_2021.pdf."""

from pathlib import Path
from fpdf import FPDF

PAPERS = {
    2020: [
        "Q1. (a) What is a DBMS? State two advantages over a file system. (b) Define primary key and foreign key.",
        "Q2. Explain normalization. Describe 1NF, 2NF and 3NF with suitable examples.",
        "Q3. What is a transaction? Explain the ACID properties.",
        "Q4. Draw an ER diagram for a library management system.",
    ],
    2021: [
        "Q1. (a) Explain the three-level architecture of DBMS. (b) What is data independence?",
        "Q2. What is a functional dependency? Explain 3NF and BCNF with examples.",
        "Q3. Explain different types of joins in SQL with examples.",
        "Q4. Differentiate between candidate key, super key and primary key.",
    ],
    2022: [
        "Q1. (a) Define DBMS and list its advantages. (b) What is referential integrity?",
        "Q2. Why is normalization needed? Normalize a given Student table up to 3NF.",
        "Q3. Explain ACID properties of a transaction with an example.",
        "Q4. Write SQL queries using GROUP BY and HAVING clauses.",
    ],
    2023: [
        "Q1. (a) Explain the ER model with entities, attributes and relationships. (b) What is cardinality?",
        "Q2. Explain inner join, left join and full outer join in SQL.",
        "Q3. What are concurrency problems? Explain two-phase locking.",
        "Q4. Explain DDL, DML, DCL and TCL commands with examples.",
    ],
    2024: [
        "Q1. (a) What are the advantages of DBMS over a file system? (b) Define foreign key.",
        "Q2. Explain 1NF, 2NF and 3NF with examples. What are update anomalies?",
        "Q3. Explain atomicity, consistency, isolation and durability in transactions.",
        "Q4. Explain the types of SQL joins with suitable queries.",
    ],
}

out_dir = Path(__file__).parent / "papers"
out_dir.mkdir(exist_ok=True)
for year, questions in PAPERS.items():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, f"BCA Semester Examination {year}\nDatabase Management Systems (SAMPLE PAPER)")
    pdf.ln(4)
    pdf.set_font("Helvetica", size=11)
    for q in questions:
        pdf.multi_cell(0, 6, q)
        pdf.ln(3)
    path = out_dir / f"dbms_{year}.pdf"
    pdf.output(str(path))
    print("Created", path.name)
