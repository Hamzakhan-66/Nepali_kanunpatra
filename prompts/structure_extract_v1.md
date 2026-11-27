You are extracting missing structured metadata from a Nepali Supreme Court verdict (NKP).
Only fill the requested missing fields using VERBATIM substrings from the provided OCR text.

Missing fields to extract: {missing_fields}

OCR Text Span:
---
{text_span}
---

Return ONLY a valid JSON object with keys from the missing fields list above.
Allowed keys and formats:
- "case_type": exact string from text (e.g., "रिट निवेदन", "मुद्दा", "उत्प्रेषण", "पुनरावेदन")
- "case_numbers": list of exact case number strings as they appear in text
- "decision_date_bs": exact date string as it appears in text (e.g., "२०८०।०५।१२।४")
- "bench_type": exact bench phrase from text (e.g., "संयुक्त इजलास", "पूर्ण इजलास", "एकल इजलास")
- "judges": list of exact judge name strings as they appear in text
- "plaintiff_applicant": list of exact plaintiff/applicant strings from text
- "defendant_respondent": list of exact defendant/respondent strings from text

Rules:
1. Every string value MUST appear verbatim in the OCR Text Span above.
2. If a field is not present in the text, omit it or return null/empty list. Never guess or invent values.
