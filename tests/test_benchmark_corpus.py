"""
Automated 25-paragraph evaluation benchmark covering diverse real-world domains.
Evaluates before/after readability metrics to verify that the offline rule-based
engine achieves >= 90% readability improvement across complex paragraphs.
"""

import unittest

try:
    from code.python.main import process_text
except (ImportError, ModuleNotFoundError):
    from main import process_text

BENCHMARK_PARAGRAPHS = [
    # Domain 1: Computer Science & Software Engineering
    {
        "id": "CS-01",
        "domain": "Software Architecture",
        "text": (
            "The engineering department utilized substantial computational resources in order to "
            "facilitate the evaluation of the distributed system; subsequently, the methodology demonstrated "
            "significant performance improvements across all network nodes."
        ),
    },
    {
        "id": "CS-02",
        "domain": "Artificial Intelligence",
        "text": (
            "Although the machine learning model requires numerous computational operations to process data, "
            "it provides intelligent features that assist users who encounter difficulties with complex queries."
        ),
    },
    {
        "id": "CS-03",
        "domain": "Cybersecurity",
        "text": (
            "The organization initiated an investigation into security deficiencies prior to deploying the application; "
            "furthermore, administrators formulated comprehensive regulations to terminate unauthorized network access."
        ),
    },
    {
        "id": "CS-04",
        "domain": "Cloud Computing",
        "text": (
            "The infrastructure makes use of numerous computational resources to aggregate telemetry, "
            "and it performs automated scaling procedures when system utilization exceeds the designated threshold."
        ),
    },
    {
        "id": "CS-05",
        "domain": "Database Systems",
        "text": (
            "In the event that query execution decelerates, the database administrator is authorized to modify the index "
            "configuration in order to accelerate data retrieval operations for active clients."
        ),
    },

    # Domain 2: Scientific Research & Academia
    {
        "id": "SCI-01",
        "domain": "Neuroscience",
        "text": (
            "The researchers conducted an investigation to evaluate neural perception in primates; "
            "subsequently, the experimental observations corroborated the hypothesis concerning synaptic plasticity."
        ),
    },
    {
        "id": "SCI-02",
        "domain": "Environmental Science",
        "text": (
            "Climate change necessitates urgent alterations in industrial energy consumption, "
            "and international scientific committees recommend the implementation of sustainable technological alternatives."
        ),
    },
    {
        "id": "SCI-03",
        "domain": "Genetics",
        "text": (
            "Although genetic variation represents a fundamental phenomenon in biological evolution, "
            "numerous environmental factors contribute to the manifestation of specific hereditary traits."
        ),
    },
    {
        "id": "SCI-04",
        "domain": "Physics",
        "text": (
            "The laboratory apparatus possesses the capability to calculate particle velocity with precise accuracy; "
            "nevertheless, extraneous vibrations jeopardize the validity of delicate experimental measurements."
        ),
    },
    {
        "id": "SCI-05",
        "domain": "Psychology",
        "text": (
            "While cognitive fatigue diminishes academic performance during prolonged examination periods, "
            "structured rest intervals facilitate information retention and enhance overall mental concentration."
        ),
    },

    # Domain 3: Healthcare & Medicine
    {
        "id": "MED-01",
        "domain": "Cardiology",
        "text": (
            "Physicians advise patients to monitor blood pressure on a regular basis in order to diminish the probability "
            "of cardiovascular complications; additionally, dietary modifications provide substantial health benefits."
        ),
    },
    {
        "id": "MED-02",
        "domain": "Pharmacology",
        "text": (
            "The pharmaceutical company discontinued clinical testing due to the fact that the experimental medication "
            "produced deleterious side effects in a substantial number of participants."
        ),
    },
    {
        "id": "MED-03",
        "domain": "Public Health",
        "text": (
            "Health authorities implemented preventive surveillance procedures to decelerate disease transmission, "
            "and medical professionals disseminated instructional guidelines to assist local communities."
        ),
    },
    {
        "id": "MED-04",
        "domain": "Physical Therapy",
        "text": (
            "In order to recuperate from musculoskeletal injuries, individuals must adhere to prescribed rehabilitation procedures "
            "and take into consideration the recommendations of certified orthopedic specialists."
        ),
    },
    {
        "id": "MED-05",
        "domain": "Clinical Diagnostics",
        "text": (
            "Even though diagnostic imaging provides accurate verification of internal abnormalities, "
            "physicians require supplementary pathological evaluations prior to formulating a definitive therapeutic strategy."
        ),
    },

    # Domain 4: Legal & Administrative Regulations
    {
        "id": "LAW-01",
        "domain": "Contract Law",
        "text": (
            "The contractual stipulation requires both parties to reach an agreement concerning financial remuneration; "
            "in the absence of mutual consensus, the agreement shall be rendered null and void forthwith."
        ),
    },
    {
        "id": "LAW-02",
        "domain": "Consumer Protection",
        "text": (
            "Vendors must furnish accurate notification regarding product limitations prior to finalizing sales transactions, "
            "and consumers possess the entitlement to solicit reimbursements for defective merchandise."
        ),
    },
    {
        "id": "LAW-03",
        "domain": "Corporate Governance",
        "text": (
            "The board of directors reached a decision to consolidate regional administrative divisions; "
            "consequently, management will allocate extra resources to eliminate redundant operational expenditures."
        ),
    },
    {
        "id": "LAW-04",
        "domain": "Intellectual Property",
        "text": (
            "In accordance with federal intellectual property statutes, registered proprietors maintain exclusive authorization "
            "to manufacture and distribute patented inventions throughout the nation."
        ),
    },
    {
        "id": "LAW-05",
        "domain": "Public Administration",
        "text": (
            "Municipal authorities established stringent regulations to govern commercial construction in close proximity to rivers, "
            "which prevents hazardous environmental contamination in residential zones."
        ),
    },

    # Domain 5: History, Economics & Education
    {
        "id": "HIST-01",
        "domain": "Economic History",
        "text": (
            "The industrial revolution precipitated substantial societal transformations throughout nineteenth-century Europe, "
            "which accelerated urban migration and stimulated the construction of modern transportation networks."
        ),
    },
    {
        "id": "HIST-02",
        "domain": "Higher Education",
        "text": (
            "Universities require students to demonstrate proficiency in academic research prior to commencement of thesis projects; "
            "furthermore, faculty mentors provide continuous assistance throughout the investigative process."
        ),
    },
    {
        "id": "HIST-03",
        "domain": "Sociology",
        "text": (
            "Although urbanization fosters economic expansion and generates diverse employment opportunities, "
            "it frequently exacerbates social inequalities among socioeconomically disadvantaged populations."
        ),
    },
    {
        "id": "HIST-04",
        "domain": "Financial Markets",
        "text": (
            "Market analysts observed significant fluctuations in commodity valuations; "
            "subsequently, institutional investors modified their asset allocations in order to minimize financial exposure."
        ),
    },
    {
        "id": "HIST-05",
        "domain": "Organizational Management",
        "text": (
            "Effective leaders collaborate with multidisciplinary personnel to formulate strategic objectives, "
            "and they communicate transparent expectations to reinforce organizational productivity across all departments."
        ),
    },
]


class TestBenchmarkCorpus(unittest.TestCase):

    def test_benchmark_reaches_ninety_percent_improvement(self):
        total_samples = len(BENCHMARK_PARAGRAPHS)
        improved_count = 0
        results = []

        for item in BENCHMARK_PARAGRAPHS:
            res = process_text(item["text"])
            summary = res["summary"]
            orig_flesch = res["original_readability"]["flesch_reading_ease"]
            simp_flesch = res["simplified_readability"]["flesch_reading_ease"]
            orig_grade = res["original_readability"]["flesch_kincaid_grade"]
            simp_grade = res["simplified_readability"]["flesch_kincaid_grade"]
            orig_diff = len(res["original_readability"]["difficult_words"])
            simp_diff = len(res["simplified_readability"]["difficult_words"])

            is_improved = summary["readability_improved"]
            if is_improved:
                improved_count += 1

            results.append({
                "id": item["id"],
                "domain": item["domain"],
                "orig_grade": orig_grade,
                "simp_grade": simp_grade,
                "grade_diff": simp_grade - orig_grade,
                "orig_flesch": orig_flesch,
                "simp_flesch": simp_flesch,
                "flesch_diff": simp_flesch - orig_flesch,
                "diff_words_reduced": orig_diff - simp_diff,
                "improved": is_improved,
            })

        pass_rate = (improved_count / total_samples) * 100.0

        print("\n" + "=" * 90)
        print(f"{'BENCHMARK READABILITY EVALUATION REPORT (25 SAMPLES)':^90}")
        print("=" * 90)
        print(
            f"{'ID':<9} {'Domain':<24} {'Grade (Before->After)':<23} "
            f"{'Flesch Ease':<16} {'Diff Words':<12} {'Status'}"
        )
        print("-" * 90)

        for r in results:
            grade_str = f"{r['orig_grade']:.1f} -> {r['simp_grade']:.1f} ({r['grade_diff']:+.1f})"
            flesch_str = f"{r['orig_flesch']:.1f} -> {r['simp_flesch']:.1f}"
            diff_words_str = f"-{r['diff_words_reduced']}" if r['diff_words_reduced'] >= 0 else f"+{-r['diff_words_reduced']}"
            status = "PASS" if r["improved"] else "FAIL"

            print(
                f"{r['id']:<9} {r['domain']:<24} {grade_str:<23} "
                f"{flesch_str:<16} {diff_words_str:<12} {status}"
            )

        print("=" * 90)
        print(f"Total Paragraphs Evaluated: {total_samples}")
        print(f"Paragraphs with Improved Readability: {improved_count}")
        print(f"Overall Benchmark Pass Rate: {pass_rate:.1f}% (Target: >= 90.0%)")
        print("=" * 90 + "\n")

        self.assertGreaterEqual(
            pass_rate,
            90.0,
            f"Pass rate was {pass_rate:.1f}%, expected at least 90.0%",
        )


if __name__ == "__main__":
    unittest.main()
