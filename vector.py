import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


# --------------------------------------------------
# 1. REAL CLEANING SERVICE WEBSITES
# --------------------------------------------------

urls = [
    "https://bestqualityservices.pk/",
    "https://cleanex.pk/",
    "https://urbankingservices.com/"
]


# --------------------------------------------------
# 2. LOAD EMBEDDING MODEL
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# --------------------------------------------------
# 3. FETCH WEBSITE TEXT AND CREATE CHUNKS
# --------------------------------------------------

documents = []
metadata = []


for url in urls:

    print("\nFetching:", url)

    try:

        response = requests.get(
            url,
            timeout=15,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        print("Status Code:", response.status_code)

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

        # Clean extra spaces
        text = " ".join(text.split())

        print(
            "Characters extracted:",
            len(text)
        )

        # --------------------------------------------------
        # SPLIT TEXT INTO CHUNKS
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

        print(
            "Chunks created:",
            len(chunks)
        )

        # Store useful chunks
        for chunk in chunks:

            if len(chunk.strip()) > 50:

                documents.append(chunk)

                metadata.append({
                    "website": url
                })

    except requests.RequestException as e:

        print(
            "Error accessing website:",
            e
        )


# --------------------------------------------------
# 4. CHECK EXTRACTED DATA
# --------------------------------------------------

print("\n" + "=" * 60)
print("TOTAL WEBSITE CHUNKS:", len(documents))
print("=" * 60)


if len(documents) == 0:

    print("No website data was extracted.")
    exit()


# --------------------------------------------------
# 5. CREATE EMBEDDINGS
# --------------------------------------------------

print("\nCreating embeddings...")

embeddings = model.encode(
    documents,
    show_progress_bar=True
)

embeddings = np.array(
    embeddings
).astype("float32")


# --------------------------------------------------
# 6. CREATE FAISS DATABASE
# --------------------------------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)


print(
    "\nDocuments stored in FAISS:",
    index.ntotal
)


# --------------------------------------------------
# 7. REUSABLE SEARCH FUNCTION
# --------------------------------------------------

def search_website(query, k=5):

    print("\n" + "=" * 60)
    print("SEARCH QUERY:", query)
    print("=" * 60)

    # Convert query into embedding
    query_embedding = model.encode(
        [query]
    )

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    # Number of results
    k = min(k, index.ntotal)

    # Search FAISS
    distances, results = index.search(
        query_embedding,
        k
    )

    retrieved_results = []

    # Collect results
    for i in results[0]:

        result = {
            "website": metadata[i]["website"],
            "information": documents[i],
            "distance": float(
                distances[0][list(results[0]).index(i)]
            )
        }

        retrieved_results.append(result)

    return retrieved_results


# --------------------------------------------------
# 8. TEST THE SEARCH FUNCTION
# --------------------------------------------------

query = "How can customers contact the company?"

results = search_website(
    query,
    k=5
)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\nMost Relevant Website Information:")
print("-" * 60)

for result in results:

    print(
        "\nWebsite:",
        result["website"]
    )

    print(
        "Information:",
        result["information"][:500]
    )

    print("-" * 60)