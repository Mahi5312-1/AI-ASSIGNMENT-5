"""
============================================================
Q3: KNOWLEDGE GRAPHS — FULL ANSWER (THEORY + CODE)
============================================================

WHAT IS A KNOWLEDGE GRAPH?
------------------------------------------------------------
A Knowledge Graph (KG) is a structured representation of
real-world entities and their relationships in the form of
a graph.

It represents knowledge using triples:
    (Subject, Predicate, Object)

Example:
    (Alice, enrolledIn, AI)

COMPONENTS OF KNOWLEDGE GRAPH:
------------------------------------------------------------
1. Entities:
   Real-world objects (Student, Course, City, etc.)

2. Relationships:
   Connections between entities (enrolledIn, locatedIn)

3. Triples:
   Basic unit (Subject, Predicate, Object)

4. Ontology:
   Schema defining classes and relationships using:
   - RDF (Resource Description Framework)
   - RDFS (Schema)
   - OWL (Web Ontology Language)

5. Inference:
   Ability to derive new knowledge from existing data

APPLICATIONS:
------------------------------------------------------------
- Search engines (Google Knowledge Graph)
- Recommendation systems
- Question answering systems
- Semantic web

EXAMPLES OF KNOWLEDGE GRAPHS:
------------------------------------------------------------
- Google Knowledge Graph
- Wikidata
- DBpedia
- YAGO

------------------------------------------------------------
TOOLS FOR BUILDING KNOWLEDGE GRAPHS:
------------------------------------------------------------
1. RDFLib       : Python library for RDF and SPARQL
2. Protégé      : GUI ontology editor (OWL)
3. Neo4j        : Graph DB using Cypher query language
4. Apache Jena  : Java RDF framework with reasoning
5. GraphDB      : RDF triplestore with visualization
6. Stardog      : Enterprise KG platform
7. Amazon Neptune : Cloud graph database
8. Wikidata     : Public KG with SPARQL endpoint

In this implementation, we use RDFLib because it:
- Supports W3C standards (RDF, OWL, SPARQL)
- Is easy to use in Python
- Allows querying and reasoning

============================================================
IMPLEMENTATION: UNIVERSITY KNOWLEDGE GRAPH
============================================================
"""

from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, RDFS, OWL, XSD, FOAF

BASE_URI = "http://example.org/university#"


# ------------------------------------------------------------
# SCHEMA CREATION (ONTOLOGY)
# ------------------------------------------------------------

def create_schema(g, UNI):

    classes = ["Student", "Course", "Department"]

    for c in classes:
        g.add((UNI[c], RDF.type, OWL.Class))

    # Relationships
    g.add((UNI.enrolledIn, RDF.type, OWL.ObjectProperty))
    g.add((UNI.belongsTo, RDF.type, OWL.ObjectProperty))

    # Attributes
    g.add((UNI.name, RDF.type, OWL.DatatypeProperty))
    g.add((UNI.grade, RDF.type, OWL.DatatypeProperty))


# ------------------------------------------------------------
# DATA POPULATION
# ------------------------------------------------------------

def populate_data(g, UNI):

    # Departments
    departments = ["CSE", "ECE"]

    for d in departments:
        g.add((UNI[d], RDF.type, UNI.Department))
        g.add((UNI[d], UNI.name, Literal(d)))

    # Courses
    courses = [
        ("AI", "CSE"),
        ("DBMS", "CSE"),
        ("Networks", "ECE")
    ]

    for course, dept in courses:
        g.add((UNI[course], RDF.type, UNI.Course))
        g.add((UNI[course], UNI.name, Literal(course)))
        g.add((UNI[course], UNI.belongsTo, UNI[dept]))

    # Students and grades
    students = [
        ("Alice", [("AI", 9.0), ("DBMS", 8.5)]),
        ("Bob", [("AI", 7.5), ("Networks", 8.0)]),
        ("Priya", [("AI", 9.5), ("DBMS", 9.0)])
    ]

    for student, course_list in students:
        g.add((UNI[student], RDF.type, UNI.Student))
        g.add((UNI[student], FOAF.name, Literal(student)))

        for course, grade in course_list:
            g.add((UNI[student], UNI.enrolledIn, UNI[course]))
            g.add((UNI[course], UNI.grade,
                   Literal(grade, datatype=XSD.float)))


# ------------------------------------------------------------
# SPARQL QUERIES
# ------------------------------------------------------------

def run_queries(g):

    print("\nAverage grade per course")

    query1 = """
    PREFIX uni: <http://example.org/university#>
    SELECT ?course (AVG(?grade) AS ?avgGrade)
    WHERE {
        ?course uni:grade ?grade .
    }
    GROUP BY ?course
    """

    for row in g.query(query1):
        avg = float(row.avgGrade)  # FIXED ERROR
        course_name = row.course.split("#")[-1]
        print(f"{course_name} : {round(avg, 2)}")


    print("\nCourses with high grades (>= 9)")

    query2 = """
    PREFIX uni: <http://example.org/university#>
    SELECT ?course ?grade
    WHERE {
        ?course uni:grade ?grade .
        FILTER(?grade >= 9)
    }
    """

    for row in g.query(query2):
        course_name = row.course.split("#")[-1]
        print(f"{course_name} : {float(row.grade)}")


# ------------------------------------------------------------
# SIMPLE RECOMMENDATION
# ------------------------------------------------------------

def recommend_courses(g, UNI, student):

    print(f"\nRecommended courses for {student}")

    query = f"""
    PREFIX uni: <{BASE_URI}>
    PREFIX foaf: <http://xmlns.com/foaf/0.1/>

    SELECT ?courseName
    WHERE {{
        ?s foaf:name "{student}" ;
           uni:enrolledIn ?c1 .

        ?c1 uni:belongsTo ?dept .

        ?c2 uni:belongsTo ?dept ;
            uni:name ?courseName .

        FILTER(?c1 != ?c2)
    }}
    """

    results = set()

    for row in g.query(query):
        results.add(str(row.courseName))

    for course in results:
        print(course)


# ------------------------------------------------------------
# GRAPH STATISTICS
# ------------------------------------------------------------

def graph_stats(g):

    print("\nGraph statistics")
    print("Total triples:", len(g))


# ------------------------------------------------------------
# MAIN FUNCTION
# ------------------------------------------------------------

def main():

    g = Graph()
    UNI = Namespace(BASE_URI)

    g.bind("uni", UNI)

    create_schema(g, UNI)
    populate_data(g, UNI)

    print("Knowledge Graph created successfully")

    graph_stats(g)
    run_queries(g)
    recommend_courses(g, UNI, "Priya")


if __name__ == "__main__":
    main()