# Cloud Backup, Access Control, and Compliance SOP

**Document ID:** SEC-OPS-014  
**Owner:** Cloud Security & Infrastructure Operations  
**Compliance Scope:** SOC 2 Type II, ISO 27001  

## 1. Cloud Backup and Disaster Recovery Policy

Production data stores follow a **3-2-1-1 backup strategy**: three copies of data across two distinct storage classes, with one copy replicated to a geographically separate cloud region and one immutable (WORM / Object Lock) copy protected against ransomware deletion.

### Recovery Objectives (RPO & RTO)
- **Tier-0 Core Databases (PostgreSQL primary & vector stores):**
  - **RPO (Recovery Point Objective):** 15 minutes via continuous WAL archiving.
  - **RTO (Recovery Time Objective):** 60 minutes via automated regional restore runbooks.
- **Tier-1 Object Storage & Uploaded Documents:**
  - **RPO:** 1 hour via cross-region asynchronous replication.
  - **RTO:** 2 hours.
- **Tier-2 Analytics & Reporting Warehouses:**
  - **RPO:** 24 hours (nightly snapshots).
  - **RTO:** 8 hours.

### Retention Schedules and Verification
- **Daily Incremental Snapshots:** Retained for 30 days.
- **Weekly Full Backups:** Retained for 12 weeks.
- **Monthly Immutable Archives:** Retained for 12 months (7 years for regulated financial audit logs).
- **Restore Drills:** Infrastructure Operations performs automated checksum validation daily and full end-to-end restore drills into an isolated staging environment **every quarter**. Restore drill logs must be signed off by the SRE Manager.

## 2. Identity and Access Control (IAM)

All production access is governed by **Least Privilege** and **Zero Standing Privileges** for administrative roles.

### Authentication Requirements
- **SSO + Hardware MFA:** Mandatory for all cloud consoles, source control, CI/CD pipelines, and production bastion hosts. SMS-based MFA is prohibited.
- **Service-to-Service Auth:** APIs authenticate using short-lived OIDC tokens or rotated secret keys stored exclusively in the enterprise secrets manager. Secrets must never be committed to Git repositories.
- **API Key Rotation:** Static API tokens and database credentials rotate at least every **90 days** (or immediately upon personnel offboarding or suspected exposure).

### Break-Glass Emergency Access
- Two hardware-key-protected break-glass accounts exist per production cloud account.
- Use of a break-glass account triggers an immediate P1 security alert to the SOC and requires a ticket reference plus post-use credential rotation within 24 hours.

## 3. Compliance Monitoring and Audit Evidence

- **Access Reviews:** Quarterly user access reviews are conducted by department managers and Cloud Security; unapproved entitlements are revoked within 5 business days.
- **Encryption Standards:** All data in transit uses TLS 1.3 (minimum TLS 1.2); all data at rest (databases, snapshots, and object buckets) uses AES-256 with KMS-managed keys rotated annually.
- **Audit Logging:** Immutable audit trails (API access logs, IAM policy changes, and database DDL changes) are centralized in the SIEM and retained for at least **365 days** in hot/warm storage.
