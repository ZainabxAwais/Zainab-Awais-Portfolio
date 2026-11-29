# Lead Management Automation

## Overview
An automated lead management workflow built using n8n to streamline lead collection, validation, record-keeping, and customer communication.

The workflow receives lead submissions through a webhook, validates the submitted information, stores lead details in Google Sheets, and sends personalized confirmation emails to valid leads.

## Workflow

1. **Webhook:** Receives incoming lead submissions through an HTTP POST request.
2. **Lead Validation:** Checks whether required information is provided and whether the budget is valid.
3. **Google Sheets:** Stores lead information in a centralized spreadsheet.
4. **Gmail:** Sends a personalized confirmation email for valid submissions.
5. **Webhook Response:** Returns an appropriate HTTP response based on the validation result.

## Key Features
- Automated lead collection through webhooks
- Input validation and conditional workflow routing
- Centralized lead storage using Google Sheets
- Personalized email confirmations
- Separate handling of valid and invalid submissions
- HTTP 200 success and HTTP 400 error responses

## Technologies Used
- n8n
- Webhooks (HTTP POST)
- Google Sheets
- Gmail
- Hoppscotch

## Workflow Architecture

```mermaid
flowchart TD
    A["Lead Submission"] --> B["Webhook"]
    B --> C["Validate Lead"]
    C -->|Valid| D["Save Lead to Google Sheets"]
    D --> E["Send Confirmation Email"]
    E --> F["Success Response (200)"]
    C -->|Invalid| G["Set Invalid Status"]
    G --> H["Save Lead to Google Sheets"]
    H --> I["Error Response (400)"]
```

## Testing
The workflow was tested using Hoppscotch with both valid and invalid lead submissions.

- Valid submissions were successfully stored, followed by personalized confirmation emails and HTTP 200 responses.
- Invalid submissions were recorded with an appropriate status and returned HTTP 400 responses.

