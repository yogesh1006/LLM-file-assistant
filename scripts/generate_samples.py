"""Regenerate the collection of fictional dummy resumes across TXT, DOCX, PDF formats."""
from pathlib import Path
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1] / 'resumes'
DATA = [
    ('Aarav Mehta', 'Python Backend Engineer', 'Python, FastAPI, PostgreSQL, Docker', '3 years building REST APIs and batch processing jobs', 'pdf'),
    ('Maya Kapoor', 'Frontend React Developer', 'React, TypeScript, Redux, CSS', '4 years building accessible dashboards and design systems', 'docx'),
    ('Rohan Shah', 'Full Stack Engineer', 'Python, Django, React, PostgreSQL', '5 years developing end-to-end web applications', 'txt'),
    ('Anika Rao', 'Data Analyst', 'Python, Pandas, SQL, Power BI', '2 years preparing automated analytics reports', 'pdf'),
    ('Kabir Sethi', 'Java Engineer', 'Java, Spring Boot, MySQL, AWS', '6 years building scalable microservices', 'docx'),
    ('Sara Fernandes', 'QA Automation Engineer', 'Python, Pytest, Selenium, Playwright', '3 years building automated test suites', 'txt'),
    ('Dev Nair', 'DevOps Engineer', 'Terraform, AWS, Kubernetes, Linux', '4 years managing CI/CD and infrastructure', 'pdf'),
    ('Isha Verma', 'Node.js Backend Engineer', 'Node.js, Express, MongoDB, Redis', '4 years designing REST APIs and background workers', 'docx'),
    ('Leena Menon', 'Data Engineer', 'Python, Apache Airflow, BigQuery, dbt',
     '6 years using Python to reconcile warehouse loads with order records', 'txt', 'BTech in Computer Science',
     'Built daily freshness checks for shipment tables and replayed missing partitions.'),
    ('Nikhil Batra', 'Android Engineer', 'Kotlin, Jetpack Compose, Room, Espresso',
     '4 years using Kotlin to build transit apps for unreliable connections', 'pdf', 'BE in Information Technology',
     'Cached route maps on device and queued ticket validations until connectivity returned.'),
    ('Tara Bose', 'Product Designer', 'Figma, Interaction Design, Prototyping, Design Systems',
     '5 years designing checkout and returns flows for online shops', 'docx', 'BDes in Interaction Design',
     'Tested three return-label layouts with shoppers and documented reusable form components.'),
    ('Omar Qureshi', 'Network Engineer', 'BGP, OSPF, Wireshark, Cisco IOS',
     '7 years maintaining routing and connectivity across branch offices', 'txt', 'BE in Electronics and Communication',
     'Traced intermittent call drops to a congested uplink using packet captures.'),
    ('Meera Kulkarni', 'Demand Planner', 'Demand Forecasting, Excel, SAP IBP, Inventory Planning',
     '4 years forecasting seasonal demand for spare parts', 'pdf', 'MBA in Operations',
     'Backtested safety-stock levels against stockouts and excess inventory.'),
    ('Noah Dsouza', 'iOS Engineer', 'Swift, SwiftUI, Core Data, XCTest',
     '3 years using Swift to develop appointment booking features', 'docx', 'BSc in Computer Science',
     'Added offline booking drafts and wrote UI tests for interrupted checkouts.'),
    ('Priya Iyer', 'Geospatial Analyst', 'QGIS, PostGIS, GDAL, Cartography',
     '3 years mapping public transport access across city districts', 'txt', 'MSc in Geoinformatics',
     'Joined walking-distance polygons to census blocks to locate gaps in bus coverage.'),
    ('Arjun Das', 'Embedded Firmware Engineer', 'C, FreeRTOS, I2C, Logic Analyzers',
     '6 years developing low-power firmware for field sensors', 'pdf', 'BTech in Electronics',
     'Traced a missed sensor interrupt and validated the fix across sleep cycles.'),
    ('Zoya Malik', 'UX Researcher', 'Usability Testing, Interview Design, Thematic Analysis, Dovetail',
     '4 years researching how small retailers manage stock', 'docx', 'MA in Psychology',
     'Observed stock counts in six shops and tested a simpler way to record damaged goods.'),
    ('Kiran Joshi', 'Site Reliability Engineer', 'Terraform, AWS, Kubernetes, Linux',
     '5 years using Kubernetes to operate billing services', 'txt', 'BE in Computer Engineering',
     'Repaired stalled invoice workers and tested recovery during a Kubernetes node upgrade.'),
    ('Aditi Sen', 'Financial Planning Analyst', 'Financial Modeling, Excel, Power Query, Variance Analysis',
     '5 years preparing budgets and rolling forecasts for retail stores', 'pdf', 'BCom in Finance',
     'Built a cash-flow forecast and separated freight cost changes from sales volume effects.'),
    ('Adil Mirza', 'Technical Writer', 'OpenAPI, Markdown, Git, API Documentation',
     '3 years writing integration guides for payment APIs', 'docx', 'BA in English',
     'Created a webhook onboarding guide with examples of retries and duplicate deliveries.'),
    ('Nila Krishnan', 'Machine Learning Engineer', 'Python, PyTorch, MLflow, scikit-learn',
     '5 years using Python to train and evaluate product classifiers', 'txt', 'MSc in Data Science',
     'Compared classifiers on rare product categories and tracked recall by category.'),
    ('Vivaan Sood', 'Analytics Engineer', 'BigQuery, dbt, Python, Apache Airflow',
     '3 years using Python to reconcile subscription invoices with warehouse events', 'pdf', 'BSc in Statistics',
     'Scheduled a dbt revenue model in Apache Airflow and checked renewal totals in BigQuery.'),
    ('Farah Ali', 'Frontend Accessibility Engineer', 'React, TypeScript, Redux, CSS',
     '4 years using React to build accessible public service forms', 'docx', 'BSc in Human Computer Interaction',
     'Fixed focus order in a permit form and tested screen-reader announcements after validation.'),
    ('Ishan Roy', 'Audio Software Engineer', 'C++, JUCE, DSP, CMake',
     '6 years using C++ to develop real-time audio effects', 'txt', 'BE in Electrical Engineering',
     'Reduced clicks during parameter changes in a multiband equalizer.'),
    ('Kavya Prasad', 'Supply Chain Analyst', 'SQL, OR-Tools, BigQuery, Python',
     '3 years planning delivery routes for regional distribution centers', 'pdf', 'MSc in Industrial Engineering',
     'Queried shipment windows in BigQuery and used OR-Tools to allocate vans to routes.'),
    ('Ethan Pinto', 'Database Administrator', 'PostgreSQL, pgBackRest, SQL, Replication',
     '8 years managing transactional databases for booking services', 'docx', 'BSc in Information Systems',
     'Rehearsed point-in-time recovery and measured replica lag during a ticket sale.'),
    ('Anya Paul', 'Learning Experience Designer', 'Instructional Design, Articulate Storyline, LMS, Assessment Design',
     '2 years developing practice-based courses for support teams', 'txt', 'MA in Education',
     'Turned recurring refund questions into branching exercises for new support agents.'),
    ('Ravi Hegde', 'Renewable Energy Engineer', 'PVsyst, AutoCAD, Solar Design, Energy Modeling',
     '5 years designing rooftop solar arrays for commercial buildings', 'pdf', 'BE in Energy Engineering',
     'Compared inverter layouts using shade surveys and seasonal yield estimates.'),
    ('Simran Gill', 'CRM Administrator', 'Salesforce, Flow Builder, SOQL, Data Migration',
     '4 years maintaining sales and service workflows', 'docx', 'BBA in Information Systems',
     'Merged duplicate accounts and routed warranty requests by region and product line.'),
    ('Neil Thomas', 'Game Developer', 'Unity, C#, Blender, Shader Graph',
     '3 years using Unity to build interactive puzzle games', 'txt', 'BA in Game Design',
     'Profiled frame times and simplified lighting in a mobile puzzle level.'),
    ('Mitali Dey', 'Quality Systems Engineer', 'SPC, Minitab, FMEA, Root Cause Analysis',
     '6 years improving assembly-line quality for appliance manufacturers', 'pdf', 'BE in Mechanical Engineering',
     'Used control charts to isolate a fixture change that shifted gasket thickness.'),
    ('Yusuf Khan', 'Marketing Data Engineer', 'Python, Apache Airflow, BigQuery, dbt',
     '7 years measuring campaign performance for subscription products', 'docx', 'BBA in Marketing',
     'Built a Python import for ad spend and used dbt to join it to trial signups in BigQuery.'),
]


# Four distinct projects per role give the ranker overlapping skill sets.
COHORTS = [
    ("Frontend Engineer", "React, TypeScript, CSS", "Redux|Jest|GraphQL|Next.js",
     "an accessible appointment calendar|a returns dashboard|a product configurator|a multilingual storefront"),
    ("Full Stack Developer", "React, Node.js, PostgreSQL", "Redis|TypeScript|Express|Docker",
     "a courier dispatch console|a classroom attendance tracker|a loan servicing portal|a repair ticket queue"),
    ("UI Platform Engineer", "React, Storybook, TypeScript", "CSS|Playwright|Redux|Figma",
     "a high contrast component library|a visual regression suite|a shared form builder|a token preview tool"),
    ("Python Backend Developer", "Python, FastAPI, PostgreSQL", "Docker|AWS|Celery|Redis",
     "a payment reconciliation API|a document upload service|a batch invoice worker|a rate limiter"),
    ("Web Engineer", "Django, Python, SQL", "Docker|Celery|Redis|AWS",
     "a grant application portal|a booking reminder service|a venue search cache|a fleet maintenance site"),
    ("Data Engineer", "Python, SQL, Apache Airflow", "Spark|Snowflake|Redshift|dbt",
     "a sensor aggregation pipeline|a sales warehouse|a clickstream loader|a billing validation job"),
    ("Analytics Engineer", "SQL, dbt, Snowflake", "Tableau|Power BI|Looker|Python",
     "a retention dashboard|a margin report|a subscription funnel|a revenue audit"),
    ("Machine Learning Engineer", "Python, PyTorch, Machine Learning", "NLP|Docker|FastAPI|AWS",
     "a ticket classifier|a defect detector|a forecast endpoint|a recommendation service"),
    ("Site Reliability Engineer", "Kubernetes, Linux, Terraform", "AWS|Go|Prometheus|Grafana",
     "a failover environment|a deployment controller|a saturation alert|a service health dashboard"),
    ("Java Developer", "Java, Spring Boot, SQL", "Kafka|MySQL|AWS|Docker",
     "an order event consumer|an inventory ledger|a shipping quote API|a payroll service"),
    ("Test Automation Engineer", "Playwright, TypeScript, CI/CD", "Jest|Docker|GitHub Actions|SQL",
     "a checkout test suite|a browser test environment|a release gate|a test data validator"),
    ("Mobile Developer", "Kotlin, Android, Room", "Espresso|Firebase|Jetpack Compose|GraphQL",
     "an offline check-in flow|a delivery notification feature|a reading list|a transit schedule viewer"),
    ("Cloud Engineer", "AWS, Terraform, Docker", "Linux|Kubernetes|Python|CI/CD",
     "a logging cluster|a container platform|a backup scheduler|a deployment pipeline"),
    ("Product Designer", "Figma, User Research, Prototyping", "Accessibility|Illustrator|Usability Testing|Design Systems",
     "a screen reader friendly checkout|a navigation icon set|a mobile onboarding prototype|a shared pattern library"),
    ("Financial Analyst", "Excel, Forecasting, Budgeting", "SQL|Tableau|Power BI|VBA",
     "a cash flow model|a cost variance dashboard|a budget tracker|a quarterly reporting workbook"),
    ("Operations Analyst", "SQL, Excel, Process Mapping", "Power BI|Python|Tableau|Lean",
     "a shift coverage report|a routing planner|a backlog dashboard|a warehouse flow audit"),
    ("Business Analyst", "Excel, Requirements Gathering, Jira", "SQL|Figma|Scrum|Confluence",
     "a claims audit|a supplier prototype|a rollout backlog|a customer support playbook"),
]
FIRST_NAMES = """
Asha Ben Chiara Dinesh Elena Finn Gia Harish
Indu Joel Kiara Luis Mina Nico Orla Pavel
Quinn Rhea Soren Tanya Uma Vikram Wren Xavi
Yara Zain Alba Bruno Chloe Danish Esha Felix
Greta Hugo Iris Jonas Kunal Lara Marco Nadia
Oscar Pia Raj Sam Tessa Uday Vera Will
Yuna Zoe Amira Blake Clara Diego Eva Faisal
Grace Henry Ines Jaya Ken Lina Mateo Nora
Owen Parul Remy Sofia
""".split()
LAST_NAMES = "Bose Chen Patel Silva Das Singh Gupta Khan Park Costa Roy Ali Shah Jain Tan Reed Iyer".split()


def additional_profiles():
    for group, (role, core, extras, projects) in enumerate(COHORTS):
        primary, secondary, _ = core.split(", ")
        education = "BSc in Computer Science" if group < 13 else "Bachelor of Business Administration"
        if role == "Product Designer":
            education = "Bachelor of Design"
        for offset, (extra, project) in enumerate(zip(extras.split("|"), projects.split("|"), strict=True)):
            index = group * 4 + offset
            name = f"{FIRST_NAMES[index]} {LAST_NAMES[index % len(LAST_NAMES)]}"
            years = 2 + (group + offset * 3) % 8
            experience = f"{years} years using {primary} in delivery teams"
            if offset == 2:
                experience = f"{years} years delivering client projects"
            evidence = f"Built {project} using {secondary} and {extra}."
            yield (name, role, f"{core}, {extra}", experience,
                   ("txt", "pdf", "docx")[index % 3], education, evidence)


DATA.extend(additional_profiles())


def write_resume(i, name, title, skills, experience, fmt, education="Bachelor of Engineering", project=None):
    lines = [name, f"Role: {title}", f"Skills: {skills}", f"Experience: {experience}",
             f"Education: {education}"]
    if project:
        lines.append(f"Projects: {project}")
    lines.append(f"Portfolio: example.invalid/{i}")
    dest = ROOT / f'{i:02d}_{name.lower().replace(" ", "_")}.{fmt}'
    if fmt == "txt":
        dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif fmt == "docx":
        doc = Document()
        doc.add_heading(name, 0)
        for line in lines[1:]:
            doc.add_paragraph(line)
        doc.save(dest)
    else:
        pdf = canvas.Canvas(str(dest), pagesize=A4)
        y = 785
        for line in lines:
            for wrapped in simpleSplit(line, "Helvetica", 12, A4[0] - 108):
                pdf.drawString(54, y, wrapped)
                y -= 24
        pdf.save()


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for i, row in enumerate(DATA, 1):
        write_resume(i, *row)
    print(f"Generated {len(DATA)} fictional resumes in {ROOT}")
