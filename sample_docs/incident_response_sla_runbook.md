# Enterprise Incident Response & Escalation SLA Runbook

**Document ID:** OPS-IR-001  
**Owner:** Site Reliability Engineering (SRE)  
**Review Cadence:** Quarterly  

## 1. Severity Classification and SLA Targets

All production alerts and customer-reported incidents are triaged into three operational severity tiers. Response clocks start when an alert fires in the monitoring platform or an incident ticket is opened.

### P1 - Critical Production Outage
- **Definition:** Complete loss of a customer-facing service, data corruption risk, or confirmed security breach affecting more than 25% of active tenants.
- **Initial Acknowledgement (MTTA):** 15 minutes (24x7).
- **Target Mitigation / Recovery (MTTR):** 4 hours.
- **Status Page Update Cadence:** Every 30 minutes until resolved.
- **Bridge Requirement:** Mandatory live incident bridge chaired by the On-Call Incident Commander (IC).

### P2 - High-Impact Service Degradation
- **Definition:** Partial outage, elevated error rates above 5%, severe latency degradation (>2x p95 baseline), or failure of a non-critical workflow with no immediate workaround.
- **Initial Acknowledgement (MTTA):** 30 minutes (24x7).
- **Target Mitigation / Recovery (MTTR):** 8 hours.
- **Status Page Update Cadence:** Every 60 minutes until resolved.
- **Bridge Requirement:** Dedicated Slack incident channel; voice bridge optional at IC discretion.

### P3 - Moderate or Localized Issue
- **Definition:** Minor defect, single-tenant configuration error with an available workaround, or internal tooling degradation.
- **Initial Acknowledgement (MTTA):** 4 business hours.
- **Target Mitigation / Recovery (MTTR):** 2 business days.
- **Status Page Update Cadence:** External status page update not required; track updates in the issue tracker.

## 2. Escalation Path

1. **Tier 1 (0-15 min):** Primary On-Call Engineer acknowledges the page, verifies alert telemetry, and assigns severity.
2. **Tier 2 (15-30 min for P1, 60 min for P2):** If root cause is not isolated, page the Secondary On-Call Engineer and the owning Service Tech Lead.
3. **Tier 3 (Executive Escalation):** For any P1 incident exceeding 60 minutes without mitigation, notify the VP of Engineering, Director of SRE, and Customer Support Lead.
4. **Security Escalation:** Any suspected credential leak, unauthorized access, or data exfiltration must page the Security Operations Center (SOC) within 10 minutes regardless of initial ticket severity.

## 3. Incident Roles and Handoff

- **Incident Commander (IC):** Coordinates responders, enforces update cadence, and approves high-risk mitigation actions such as regional failover.
- **Operations Lead:** Executes technical diagnostics, rollbacks, and infrastructure changes.
- **Communications Lead:** Drafts internal executive summaries and customer-facing status updates.
- **Shift Handoff:** Active P1/P2 bridges rotate every 6 hours to prevent responder fatigue, with a written summary pinned in the incident channel before transfer.

## 4. Post-Incident Review (Blameless Postmortem)

- A blameless postmortem is **mandatory** for all P1 incidents and any P2 incident exceeding its 8-hour MTTR target.
- Draft postmortems must be published within **48 business hours** of incident resolution and reviewed in the weekly Engineering Operations meeting.
- Every postmortem must include a timeline, root cause analysis (5 Whys), contributing factors, and tracked remediation items with assigned owners and due dates.
