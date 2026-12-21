# Engineering Onboarding Guide

*Northwind Labs is a fictional company; this guide is sample data for the demo.*

## Your first week

On day 1 IT provisions your laptop, email, the code repository and the cloud console. You are paired with an onboarding buddy who answers questions for your first 6 weeks. By the end of week 1 you should have your local environment running and have merged one small change, such as a documentation fix, to learn the pipeline.

## Code review and releases

Every pull request needs at least 1 approving review. Changes to the payments service need 2 approvals, one of them from a member of the payments team. Production deploys are frozen on Fridays after 14:00 UTC and during the last week of each quarter, except for fixes to SEV-1 incidents. Deploys use the standard pipeline, which runs the test suite, builds the container image and rolls out gradually to 10 percent, then 50 percent, then 100 percent of traffic.

## On-call

Each service team runs a weekly on-call rotation with one primary and one secondary engineer. Rotations start on Monday at 10:00 UTC. New engineers shadow the rotation for 2 cycles before joining it. The primary must acknowledge a page within 10 minutes; if they do not, it escalates to the secondary and then to the engineering manager. On-call engineers receive a stipend of 150 USD per week on call plus compensatory time off after any night-time page.

## Incidents and postmortems

For SEV-1 and SEV-2 incidents a blameless postmortem must be published within 5 business days. It contains a timeline, the root cause, customer impact and follow-up actions with owners. Follow-up actions are tracked in the engineering backlog and reviewed monthly.

## Common errors

**ERR-5021** means the payments gateway timed out upstream. The request may or may not have been processed, so retry only with the same idempotency key to avoid double charges. **ERR-4090** means a duplicate idempotency key was used with different request parameters; generate a new key and review the calling code.

## Where to ask for help

Post questions in the engineering-help channel. For access problems contact IT; for anything involving customer data contact the security team first.
