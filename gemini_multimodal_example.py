# gemini_multimodal_example.py
import os
from google import genai
import time

# Create client (SDK picks up GEMINI_API_KEY or GOOGLE_API_KEY env var)
client = genai.Client()

# Choose a Gemini model that supports multimodal inputs.
# e.g., "gemini-2.5-flash" or a model that your account has access to.
MODEL = "gemini-2.5-flash"   # change if you prefer another model

def text_only_example(prompt_text: str):
    """Send a simple text-only prompt and print the response."""
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt_text
    )
    print("=== Text-only Response ===")
    print(resp.text)
    print("==========================\n")


def upload_file_and_get_ref(local_path: str, mime_type: str):
    """
    Uploads a local file using the File API and returns the file reference object.
    (Video or image etc.)
    """
    print(f"Uploading file: {local_path} ...")
    with open(local_path, "rb") as f:
        file_obj = client.files.create(file=f, mime_type=mime_type, filename=os.path.basename(local_path))
    print("Upload initiated; waiting for server-side processing...")

    # Poll until file is processed/ready; file_obj includes an id and status fields.
    file_id = file_obj.id
    for attempt in range(30):
        status = client.files.get(file_id)
        # status object fields may vary; SDK exposes status/processing state — check its docs
        if getattr(status, "status", None) in ("PROCESSING_COMPLETE", "READY", "uploaded"):
            print("File ready.")
            return status   # contains id and other metadata
        print(".", end="", flush=True)
        time.sleep(1.5)
    raise RuntimeError("Timed out waiting for file to be processed. Check file status in Console.")


def video_plus_text_example(video_path: str, user_text_prompt: str):
    """
    Uploads a video and calls the model with both text and the uploaded video file reference.
    Prints the returned text summary/analysis.
    """
    # Upload the local video and get a file reference
    mime = "video/mp4"  # change if your file uses a different codec/container
    file_ref = upload_file_and_get_ref(video_path, mime_type=mime)

    # The SDK's model call accepts multiple content objects; provide a file reference
    # Use the file id or object depending on SDK shape. Here we pass a dict-like file ref.
    multimodal_contents = [
        user_text_prompt,
        {
            "type": "file",      # SDK uses a file reference object (copy from docs)
            "file": {"id": file_ref.id},
            "mimeType": mime
        }
    ]

    print("Calling model with text + video...")
    resp = client.models.generate_content(
        model=MODEL,
        contents=multimodal_contents,
        # optional: temperature=0.0, max_output_tokens=512, etc.
    )

    print("=== Video+Text Response ===")
    print(resp.text)
    print("===========================\n")


if __name__ == "__main__":
    # Example usage:

    # 1) Text-only
    sample_prompt = "Summarize the following text and list 3 action items:\n\nExplain transformers in 2-3 sentences."
    text_only_example(sample_prompt)

    # 2) Video + text
    # Replace with path to a short local video file (keep size under the SDK / API inline limits,
    # or follow upload options for large files per docs).
    local_video = "sample_short.mp4"
    if os.path.exists(local_video):
        video_prompt = "Summarize the visual events in this clip and list the main actors/actions."
        video_plus_text_example(local_video, video_prompt)
    else:
        print(f"Video file '{local_video}' not found. Place a small MP4 in the script folder to test video upload.")

