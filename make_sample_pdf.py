"""Creates docs/sample_dbms_notes.pdf - a small set of DBMS notes to test ExamOracle.
Replace it with your own college notes later."""

from pathlib import Path
from fpdf import FPDF

PAGES = {
    "Unit 1: Introduction to DBMS": """
A Database Management System (DBMS) is software that stores, organises and retrieves data efficiently.
Examples are MySQL, PostgreSQL, Oracle and MongoDB. Compared with a file system, a DBMS reduces data
redundancy and inconsistency, supports concurrent access by many users, provides security through user
permissions, and offers backup and recovery. The three-level architecture (ANSI-SPARC) has an external
level (user views), a conceptual level (logical structure of the whole database) and an internal level
(physical storage). Data independence means changing one level does not force changes in the level above:
logical data independence and physical data independence.""",

    "Unit 2: ER Model and Keys": """
The Entity-Relationship (ER) model describes data as entities, attributes and relationships. An entity is a
real-world object such as Student or Course. Attributes describe an entity, for example roll_no and name.
Relationships connect entities, such as a Student ENROLLS in a Course. Cardinality can be one-to-one,
one-to-many or many-to-many. A super key is any set of attributes that uniquely identifies a row. A candidate
key is a minimal super key. The primary key is the candidate key chosen by the designer, and it cannot be NULL.
A foreign key is an attribute in one table that refers to the primary key of another table and enforces
referential integrity.""",

    "Unit 3: Normalization": """
Normalization is the process of organising tables to reduce redundancy and avoid insertion, update and
deletion anomalies. It works by decomposing a table using functional dependencies.
First Normal Form (1NF): every column holds atomic (single) values and there are no repeating groups.
Second Normal Form (2NF): the table is in 1NF and every non-key attribute depends on the whole primary key,
so there are no partial dependencies. This matters when the primary key is composite.
Third Normal Form (3NF): the table is in 2NF and there are no transitive dependencies, meaning a non-key
attribute must not depend on another non-key attribute.
Boyce-Codd Normal Form (BCNF): for every functional dependency X -> Y, X must be a super key.
Example: a table Student(roll_no, name, dept_id, dept_name) has the transitive dependency
roll_no -> dept_id -> dept_name. Splitting it into Student(roll_no, name, dept_id) and
Department(dept_id, dept_name) brings it to 3NF.""",

    "Unit 4: SQL and Transactions": """
SQL commands are grouped into DDL (CREATE, ALTER, DROP), DML (SELECT, INSERT, UPDATE, DELETE),
DCL (GRANT, REVOKE) and TCL (COMMIT, ROLLBACK, SAVEPOINT). A JOIN combines rows from two tables:
INNER JOIN returns matching rows, LEFT JOIN returns all rows from the left table, and FULL OUTER JOIN
returns all rows from both. GROUP BY with aggregate functions such as COUNT, SUM and AVG summarises data,
and HAVING filters groups.
A transaction is a unit of work that must follow the ACID properties: Atomicity (all or nothing),
Consistency (the database moves from one valid state to another), Isolation (concurrent transactions do not
interfere) and Durability (committed changes survive crashes). Concurrency problems include dirty reads,
lost updates and non-repeatable reads, which are prevented using locking protocols such as two-phase
locking (2PL).""",
}

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
for title, body in PAGES.items():
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, title)
    pdf.ln(2)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, " ".join(body.split()))

out = Path(__file__).parent / "docs" / "sample_dbms_notes.pdf"
out.parent.mkdir(exist_ok=True)
pdf.output(str(out))
print("Created", out)
