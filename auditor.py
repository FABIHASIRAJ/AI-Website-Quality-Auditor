import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin


# ----------------------------------------------------------
# 3 CLEANING SERVICE WEBSITES
# ----------------------------------------------------------

urls = [
    "https://bestqualityservices.pk/",
    "https://cleanex.pk/",
    "https://urbankingservices.com/"
]


def analyze_website(url):

    print("\n" + "=" * 60)
    print("Checking:", url)
    print("=" * 60)

    try:

        # --------------------------------------------------
        # 1. FETCH WEBSITE
        # --------------------------------------------------

        response = requests.get(
            url,
            timeout=15,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        print("Status Code:", response.status_code)

        # --------------------------------------------------
        # 2. READ HTML
        # --------------------------------------------------

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # --------------------------------------------------
        # 3. WEBSITE TITLE
        # --------------------------------------------------

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else "Not found"
        )

        # --------------------------------------------------
        # 4. ALL LINKS
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 5. PAGE TEXT
        # --------------------------------------------------

        page_text = soup.get_text(
            " ",
            strip=True
        ).lower()

        # --------------------------------------------------
        # 6. CONTACT INFORMATION
        # --------------------------------------------------

        has_contact = (
            "contact" in page_text
            or "contact us" in page_text
        )

        # --------------------------------------------------
        # 7. PHONE INDICATOR
        # --------------------------------------------------

        has_phone = (
            "phone" in page_text
            or "call us" in page_text
            or "tel:" in response.text.lower()
            or "tel=" in response.text.lower()
        )

        # --------------------------------------------------
        # 8. EMAIL INDICATOR
        # --------------------------------------------------

        has_email = (
            "@" in page_text
        )

        # --------------------------------------------------
        # 9. CONTACT FORM
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 10. SOCIAL MEDIA LINKS
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 11. CTA BUTTONS / WORDS
        # --------------------------------------------------

        cta_words = [
            "book now",
            "get a quote",
            "contact us",
            "call now",
            "schedule",
            "book",
            "quote",
            "request a quote",
            "hire us"
        ]

        cta_found = []

        # Check buttons
        buttons = soup.find_all(
            ["button", "a"]
        )

        for element in buttons:

            text = element.get_text(
                " ",
                strip=True
            ).lower()

            for word in cta_words:

                if word in text:
                    cta_found.append(word)

        cta_found = list(
            set(cta_found)
        )

        # --------------------------------------------------
        # 12. MOBILE RESPONSIVENESS INDICATOR
        # --------------------------------------------------

        viewport = soup.find(
            "meta",
            attrs={
                "name": "viewport"
            }
        )

        mobile_indicator = (
            viewport is not None
        )

        # --------------------------------------------------
        # 13. BASIC PAGE COUNT INDICATOR
        # --------------------------------------------------

        internal_links = []

        for link in page_links:

            if url in link:
                internal_links.append(link)

        # Remove duplicate URLs
        internal_links = list(
            set(internal_links)
        )

        # --------------------------------------------------
        # 14. PRINT FACTUAL RESULTS
        # --------------------------------------------------

        print("\n--- AUTOMATICALLY DETECTED FACTS ---")

        print(
            "Title:",
            title
        )

        print(
            "Links Found:",
            len(page_links)
        )

        print(
            "Internal Links:",
            len(internal_links)
        )

        print(
            "Contact Information:",
            has_contact
        )

        print(
            "Phone Indicator:",
            has_phone
        )

        print(
            "Email Indicator:",
            has_email
        )

        print(
            "Contact Form:",
            contact_form
        )

        print(
            "Social Links:",
            social_links
        )

        print(
            "CTA Found:",
            cta_found
        )

        print(
            "Mobile Indicator:",
            mobile_indicator
        )

    # ------------------------------------------------------
    # ERROR HANDLING
    # ------------------------------------------------------

    except requests.RequestException as e:

        print(
            "Error while accessing website:",
            e
        )

    except Exception as e:

        print(
            "Unexpected error:",
            e
        )


# ----------------------------------------------------------
# RUN AUDIT FOR ALL WEBSITES
# ----------------------------------------------------------

for url in urls:

    analyze_website(url)