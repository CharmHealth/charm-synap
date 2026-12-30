---
id: 2026-12-16-who-chooses-what-a-synap-audit-record-keeps-of-the-retired-v
tier: critical
kinds: [evidence, silent]
ground: computer-science
status: live
researched_at: fbc56db
opened: 2026-12-16T08:47:38-08:00
closed: 2026-12-16T08:50:35-08:00
words:
  session: 4167cfa6-096e-4129-a68c-a6496781ab62
  messages:
    - 77a80abd-4e7e-4878-94f6-603f4af11c73
    - 59189e66-4ec5-4bb1-befb-b6a8a3fa91bf
---

# Who chooses what a synap audit record keeps of the retired version, and what happens when that choice fails

## The fork

Decide whether a CH-760 audit record keeps a copy of the retired version's content, who makes that choice (synap or the consuming application), in what form the consumer expresses it (an on/off setting per subsystem, a function that returns what to keep, or copying by default with an opt-out), and what happens to the supersession when the consumer's function raises or returns something that can't be stored.

## State supplied

Recorded after the fact: the stop is opened and closed after the decision was made and committed (synap commit fbc56db on ch760-memory-audit-log), not before the code.

Synap's CH-760 audit log writes one record per supersession, in the same transaction as the supersession, with new_id, old_id, subsystem, timestamp and metadata. The records are append-only and have no foreign key to the nodes they name, so they survive eviction. A record keeping only ids can say that one version replaced another, but once both versions are evicted it cannot say what either one said.

Copying content trades reconstruction ("which procedure was the agent following on March 3rd") against retention: an append-only copy can never be deleted, so if memory holds patient information the log becomes a permanent second copy of it.

Cortex's rule (decision 2026-11-21, Option C, CH-2186) is that every episode is stored stripped (agent, practice and provider ids, tool and action names, outcome, error category; no summary, patient or run metadata), and per-run fact extraction is off. synap_bridge.py blanks tool-call parameters and result summaries. Cortex's semantic facts come from bootstrap reference data (vaccine and denial codes) and from nightly consolidation of stripped episodes. Its store_relationship has no callers. A patient knowledge lookup returns empty. Cortex builds SemanticMemory without an LLM (synap_bridge.py:575), so it never supersedes facts; every audit record it writes is a procedure supersession, whose content is a schema and a field order. Synap is meant as a public library first and a cortex dependency second, so other consumers might store patient facts.

Snapshot-function failure cases: returning a value JSON can't store (a datetime works on the in-memory graph, which keeps Python objects, but json.dumps fails on SQLite, Kuzu and Postgres), assuming a field an older node lacks, or calling an external service that times out. The first two are deterministic bugs that fail the same way every run. In cortex, a failed supersession inside consolidation is caught by synap and returned as a failed result; cortex's scheduler (scheduler.py:339, CH-2187) counts failed results and logs each distinct error each night. The old version stays active. Writing an id-only record instead would let consolidation succeed, log a warning cortex doesn't surface, and permanently lose the content once the old version is evicted. Either choice leaves what memory learns unchanged; the snapshot only shapes the audit record.

## Your words

Copied from the session transcript. The ids above let the commit check confirm
each message is yours.

> who chooses: synap, in what form: field by field, when the consumer's function fails: Fail the supersession and write nothing. Memory stops learning until the function is fixed, and cortex's nightly log names the error. i think this means we need to set up the grafana dashboard for cortex but that can be a separate task you can ask the charm thread coordinator session to make

> sorry i meant consumer

## Decision

The consuming application chooses what an audit record keeps, field by field, through an optional snapshot function (procedural_audit_snapshot on CognitiveMemory, audit_snapshot on SemanticMemory), with ids only when none is given. If the function fails, the supersession fails and nothing is written; memory stops learning until the function is fixed, and cortex's nightly log names the error. A Grafana dashboard for cortex's consolidation failures is a separate task.
