// counts
MATCH (n) RETURN labels(n) AS labels, count(*) AS count;
MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS count;

// orphans
MATCH (n) WHERE size((n)--()) = 0 RETURN labels(n), n LIMIT 50;

// domain checks
MATCH (r:Recommendation)-[:TARGETS]->(t:Target) WHERE t.metric='HbA1c' RETURN r,t LIMIT 10;
MATCH (t:Target) WHERE t.metric CONTAINS 'SMBG' RETURN t LIMIT 20;