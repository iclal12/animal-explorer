
from pathlib import Path
from dotenv import load_dotenv

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load LangSmith environment variables
load_dotenv(PROJECT_ROOT / ".env")

# Import graph after loading environment variables
from src.agent.graph import app


# Animals selected for sample reports
ANIMALS = [
    "Butterfly",
    "Cat",
    "Dog",
    "Elephant",
    "Horse"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Output directory
REPORT_DIR = PROJECT_ROOT / "results" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def generate_animal_report(animal):

    print(f"\n{'=' * 50}")
    print(f"GENERATING REPORT: {animal}")
    print(f"{'=' * 50}")

    image_dir = PROJECT_ROOT / "dataset" / "images" / animal

    if not image_dir.exists():
        print(f"Image directory not found: {image_dir}")
        return False

    # Select the first available image
    images = sorted(
        image_path
        for image_path in image_dir.iterdir()
        if image_path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        print(f"No images found for {animal}")
        return False

    image_path = images[0]

    if animal == "Horse":
        image_path = images[1]

    print("Selected image:", image_path.name)

    initial_state = {
        "image_path": str(image_path),
        "predicted_animal": None,
        "confidence": None,
        "confidence_status": None,
        "retrieved_documents": [],
        "evidence_status": None,
        "report": None,
        "system_status": "started"
    }

    result = app.invoke(initial_state)

    print("Predicted animal:", result["predicted_animal"])
    print("Confidence:", result["confidence"])
    print("System status:", result["system_status"])

    if result.get("report"):

        report_path = REPORT_DIR / f"{animal.lower()}_report.txt"

        report_content = (
            f"ANIMAL EXPLORER REPORT\n"
            f"Target category: {animal}\n"
            f"Image: {image_path.name}\n"
            f"Predicted animal: {result['predicted_animal']}\n"
            f"Confidence: {result['confidence']:.4f}\n"
            f"Evidence status: {result['evidence_status']}\n\n"
            f"{result['report']}"
        )

        report_path.write_text(
            report_content,
            encoding="utf-8"
        )

        print("Report saved:", report_path)
        return True

    print(f"No report generated for {animal}.")
    return False


if __name__ == "__main__":

    successful_reports = 0

    for animal in ANIMALS:
        if generate_animal_report(animal):
            successful_reports += 1

    print("\n" + "=" * 50)
    print("REPORT GENERATION SUMMARY")
    print("=" * 50)

    print(f"Successfully generated: {successful_reports}/{len(ANIMALS)}")

    print("Output directory:", REPORT_DIR)

    assert successful_reports == 5, (
        f"Expected 5 reports, but generated {successful_reports}."
    )

    print("\nALL FIVE REPORTS GENERATED SUCCESSFULLY!")
