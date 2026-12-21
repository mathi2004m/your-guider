# Information Security Policy

*Northwind Labs is a fictional company; this policy is sample data for the demo.*

## Passwords and authentication (POL-4471)

Passwords must be at least 14 characters long. Passwords are not rotated on a schedule; they are changed only when compromise is suspected. Multi-factor authentication is mandatory for email, the VPN, the code repository and the cloud console. Hardware security keys are preferred over SMS codes, and SMS codes are only allowed as a fallback. Password managers approved by IT must be used for all shared credentials.

## Device security

All laptops must use full-disk encryption and lock automatically after 5 minutes of inactivity. Operating system updates must be installed within 14 days of release; critical security patches within 48 hours. Personal devices may only access company email through the managed mobile app and may not store customer data.

## Data classification

Data is classified as Public, Internal, Confidential or Restricted. Customer personal data and payment information are Restricted. Restricted data may only be stored in approved production systems, never in spreadsheets, chat messages or personal cloud storage. Confidential data may be shared externally only under a signed NDA.

## Reporting security incidents (POL-5102)

Report any suspected incident, including lost devices and phishing emails that were clicked, to security@northwind.example within 1 hour of discovery. Do not try to investigate on your own or delete evidence.

| Severity | Example | Security team response time |
|----------|---------|-----------------------------|
| SEV-1 | Confirmed customer data breach | 15 minutes, 24/7 |
| SEV-2 | Malware on a company laptop | 1 hour during business hours |
| SEV-3 | Suspicious email not opened | 1 business day |

## Third-party vendors

New vendors that process Confidential or Restricted data need a security review before contract signature. Reviews take about 10 business days. Vendors must hold SOC 2 Type II or ISO 27001 certification.
