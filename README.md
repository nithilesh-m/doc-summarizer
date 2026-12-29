# Document Summarization Pipeline

This is my solution for the GenAI on AWS assessment. The design uses S3 for storage, Lambda for processing, Claude Haiku 5.5 on Amazon Bedrock for the summaries, and Step Functions to connect the steps. The full design, diagrams and trade-offs are in `architecture.pdf`, and the critical thinking answers are in `explanations.txt`. For the coding part I picked Option A, document processing, because every later step depends on getting clean chunks. `document_processor.py` reads a text file, splits it when it goes over 5,000 tokens, and returns the chunks with the chunk count, character count and estimated tokens. It splits at a paragraph, line or sentence where it can, and repeats about 200 tokens between chunks so the context is not lost.

I assumed the input is UTF-8 plain text, mostly in English, and I estimate tokens as 4 characters each. This is only an estimate and will be too low for languages like Hindi or Chinese, so a real system should use the model's own token count. The AWS side is a design only and is not deployed, so the code runs locally without an AWS account. I kept the code in one file because the assignment asks for it. For production I would split it into modules with separate folders for the app, tests and infrastructure, package it with Docker, create the AWS resources with Terraform, and run the tests and deployment through a CI pipeline.

## How to run

Needs Python 3.9 or newer, with nothing to install. These commands are for Mac and Linux. On Windows, use `python` instead of `python3`.

```
python3 document_processor.py explanations.txt
python3 -m unittest
```
