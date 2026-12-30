
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama


# ==========================================================
# 1. WEBSITES
# ==========================================================

urls = [
    "https://bestqualityservices.pk/",
    "https://cleanex.pk/",
    "https://urbankingservices.com/"
]


# ==========================================================
# 2. LOAD EMBEDDING MODEL
# ==========================================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================================
# 3. STORAGE FOR FAISS
# ==========================================================

documents = []
metadata = []


# ==========================================================
# 4. FETCH WEBSITE
# ==========================================================

def fetch_website(url):

    response = requests.get(
        url,
        timeout=15,
        headers={
            "User-Agent": "Mozilla/5.0"
        }
    )

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    # Remove unnecessary elements
    for element in soup(
        ["script", "style", "noscript"]
    ):
        element.decompose()

    # Extract visible text
    text = soup.get_text(
        " ",
        strip=True
    )

    text = " ".join(text.split())

    return response, soup, text


# ==========================================================
# 5. FACTUAL AUDIT
# ==========================================================

def factual_audit(url, response, soup, text):

    links = soup.find_all(
        "a",
        href=True
    )

    page_links = set()

    for link in links:

        href = link.get("href")

        if href:

            full_url = urljoin(
                url,
                href
            )

            page_links.add(full_url)

    # ------------------------------------------------------
    # Contact
    # ------------------------------------------------------

    has_contact = (
        "contact" in text.lower()
    )

    # ------------------------------------------------------
    # Phone
    # ------------------------------------------------------

    lower_text = text.lower()

    has_phone = (
        "phone" in lower_text
        or "call us" in lower_text
        or "tel:" in response.text.lower()
        or "tel=" in response.text.lower()
    )

    # ------------------------------------------------------
    # Email
    # ------------------------------------------------------

    has_email = "@" in text

    # ------------------------------------------------------
    # Contact Form
    # ------------------------------------------------------

    forms = soup.find_all("form")

    contact_form = False

    for form in forms:

        form_text = form.get_text(
            " ",
            strip=True
        ).lower()

        if (
            "contact" in form_text
            or "name" in form_text
            or "email" in form_text
            or "message" in form_text
        ):

            contact_form = True
            break

    # ------------------------------------------------------
    # Social Media
    # ------------------------------------------------------

    social_sites = {
        "facebook": "facebook.com",
        "instagram": "instagram.com",
        "linkedin": "linkedin.com",
        "twitter": "twitter.com",
        "youtube": "youtube.com"
    }

    social_links = []

    for link in links:

        href = link.get(
            "href",
            ""
        ).lower()

        for name, domain in social_sites.items():

            if domain in href:

                social_links.append(name)

    social_links = list(
        set(social_links)
    )

    # ------------------------------------------------------
    # CTA
    # ------------------------------------------------------

    cta_words = [
        "book now",
        "get a quote",
        "contact us",
        "call now",
        "schedule",
        "book",
        "quote",
        "hire us"
    ]

    cta_found = []

    for element in soup.find_all(
        ["button", "a"]
    ):

        element_text = element.get_text(
            " ",
            strip=True
        ).lower()

        for word in cta_words:

            if word in element_text:

                cta_found.append(word)

    cta_found = list(
        set(cta_found)
    )

    # ------------------------------------------------------
    # Mobile Indicator
    # ------------------------------------------------------

    viewport = soup.find(
        "meta",
        attrs={
            "name": "viewport"
        }
    )

    mobile_indicator = (
        viewport is not None
    )

    # ------------------------------------------------------
    # Return Facts
    # ------------------------------------------------------

    return {
        "website": url,
        "status_code": response.status_code,
        "title": (
            soup.title.get_text(
                strip=True
            )
            if soup.title
            else "Not found"
        ),
        "links_found": len(page_links),
        "contact_information": has_contact,
        "phone_indicator": has_phone,
        "email_indicator": has_email,
        "contact_form": contact_form,
        "social_links": social_links,
        "cta_found": cta_found,
        "mobile_indicator": mobile_indicator
    }


# ==========================================================
# 6. PROCESS ALL WEBSITES
# ==========================================================

all_audits = []


for url in urls:

    print("\n" + "=" * 60)
    print("Checking:", url)
    print("=" * 60)

    try:

        response, soup, text = fetch_website(url)

        print(
            "Status Code:",
            response.status_code
        )

        # --------------------------------------------------
        # FACTUAL AUDIT
        # --------------------------------------------------

        audit = factual_audit(
            url,
            response,
            soup,
            text
        )

        all_audits.append(audit)

        # --------------------------------------------------
        # CREATE FAISS CHUNKS
        # --------------------------------------------------

        chunk_size = 500

        chunks = [
            text[i:i + chunk_size]
            for i in range(
                0,
                len(text),
                chunk_size
            )
        ]

        for chunk in chunks:

            if len(chunk.strip()) > 50:

                documents.append(chunk)

                metadata.append({
                    "website": url
                })

        print(
            "Characters extracted:",
            len(text)
        )

        print(
            "Chunks created:",
            len(chunks)
        )

    except requests.RequestException as e:

        print(
            "Error accessing website:",
            e
        )


# ==========================================================
# 7. CREATE FAISS DATABASE
# ==========================================================

print("\n" + "=" * 60)
print("CREATING FAISS DATABASE")
print("=" * 60)

print(
    "Total website chunks:",
    len(documents)
)


if len(documents) == 0:

    print("No website data found.")

    exit()


print("\nCreating embeddings...")


embeddings = model.encode(
    documents,
    show_progress_bar=True
)

embeddings = np.array(
    embeddings
).astype("float32")


dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)


print(
    "Documents stored in FAISS:",
    index.ntotal
)


# ==========================================================
# 8. FAISS SEARCH FUNCTION
# ==========================================================

def search_website(query, k=5):

    query_embedding = model.encode(
        [query]
    )

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    k = min(
        k,
        index.ntotal
    )

    distances, results = index.search(
        query_embedding,
        k
    )

    retrieved = []

    for position, i in enumerate(results[0]):

        retrieved.append({
            "website": metadata[i]["website"],
            "information": documents[i],
            "distance": float(
                distances[0][position]
            )
        })

    return retrieved


# ==========================================================
# 9. MULTIPLE FAISS QUERIES
# ==========================================================

queries = [
    "What services and features does this website provide?",
    "How can customers contact or book the service?",
    "What information is available about the company's services, usability and business functionality?"
]


all_retrieved = []


print("\n")
print("#" * 60)
print("FAISS RETRIEVAL")
print("#" * 60)


for query in queries:

    print("\nQuery:", query)

    query_results = search_website(
        query,
        k=5
    )

    for result in query_results:

        all_retrieved.append(result)

        print("\nWebsite:")
        print(result["website"])

        print("\nInformation:")
        print(result["information"][:500])

        print("\nDistance:")
        print(result["distance"])

        print("-" * 60)


# ==========================================================
# 10. LOCAL AI JUDGMENT FUNCTION
# ==========================================================

def ai_judgment(
    audit,
    retrieved_results
):

    retrieved_text = ""

    # Remove duplicate chunks
    seen = set()

    for result in retrieved_results:

        information = result["information"]

        key = (
            result["website"],
            information
        )

        if key in seen:
            continue

        seen.add(key)

        retrieved_text += (
            f"\nWebsite: {result['website']}\n"
            f"Information: {information[:1000]}\n"
        )

    # ------------------------------------------------------
    # AI Prompt
    # ------------------------------------------------------

    prompt = f"""

You are an AI Website Quality Auditor.

Analyze the website using ONLY the factual audit
and retrieved website information provided below.

Do NOT invent information.

Give a quality score from 0 to 100.

Consider these factors:

1. Contact information
2. Phone availability
3. Email availability
4. Contact form
5. Social media presence
6. CTA buttons
7. Mobile responsiveness indicator
8. Website content
9. Business functionality
10. Ease of customer interaction

IMPORTANT:

The factual audit contains automatically detected facts.

The retrieved information comes from the actual website.

Use both sources as evidence.

Website Audit Facts:

{audit}


Retrieved Website Information:

{retrieved_text}


Return your answer EXACTLY in this format:

AI QUALITY SCORE: XX/100

STRENGTHS:
- point
- point
- point

MISSING FEATURES:
- point
- point

WEAKNESSES:
- point
- point

RECOMMENDATIONS:
- point
- point
- point

FINAL ASSESSMENT:
Write a short evidence-based assessment of the website.
"""


    try:

        response = ollama.chat(
            model="llama3.2:3b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response[
            "message"
        ][
            "content"
        ]

    except Exception as e:

        return (
            "AI analysis failed: "
            + str(e)
        )


# ==========================================================
# 11. AI ANALYSIS FOR EACH WEBSITE
# ==========================================================

print("\n")
print("#" * 60)
print("AI WEBSITE QUALITY JUDGMENT")
print("#" * 60)


for audit in all_audits:

    website = audit["website"]

    print("\n")
    print("=" * 60)
    print("WEBSITE:", website)
    print("=" * 60)

    # ------------------------------------------------------
    # Select FAISS results for current website
    # ------------------------------------------------------

    website_results = [
        result
        for result in all_retrieved
        if result["website"] == website
    ]

    # If no result found, use all retrieved results
    if not website_results:

        website_results = all_retrieved

    # ------------------------------------------------------
    # Run Local AI
    # ------------------------------------------------------

    analysis = ai_judgment(
        audit,
        website_results
    )

    print("\n")
    print(analysis)


# ==========================================================
# 12. FINAL FACTUAL AUDIT SUMMARY
# ==========================================================

print("\n")
print("#" * 60)
print("FINAL WEBSITE AUDIT DATA")
print("#" * 60)


for audit in all_audits:

    print("\n" + "-" * 60)

    print(
        "Website:",
        audit["website"]
    )

    print(
        "Title:",
        audit["title"]
    )

    print(
        "Status:",
        audit["status_code"]
    )

    print(
        "Links:",
        audit["links_found"]
    )

    print(
        "Contact:",
        audit["contact_information"]
    )

    print(
        "Phone:",
        audit["phone_indicator"]
    )

    print(
        "Email:",
        audit["email_indicator"]
    )

    print(
        "Contact Form:",
        audit["contact_form"]
    )

    print(
        "Social:",
        audit["social_links"]
    )

    print(
        "CTA:",
        audit["cta_found"]
    )

    print(
        "Mobile:",
        audit["mobile_indicator"]
    )

    print("-" * 60)


print("\n")
print("=" * 60)
print("AUDIT COMPLETE")
print("=" * 60)