// Basic sanity queries
MATCH (t:Target) RETURN t LIMIT 25;

MATCH (r:Recommendation)-[:TARGETS]->(t:Target)
RETURN r.text AS recommendation, t.metric AS metric, t.value AS value, t.low AS low, t.high AS high, t.units AS units
LIMIT 25;

MATCH (i:Intervention)-[:IMPROVES]->(o:Outcome)
RETURN i.name AS drug, o.name AS outcome LIMIT 25;
