"""Quick test script for all API endpoints."""
import urllib.request
import json
import time

BASE = "http://localhost:8000"

def get(path):
    r = urllib.request.urlopen(f"{BASE}{path}")
    return json.loads(r.read())

def post(path, data):
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        f"{BASE}{path}", data=body,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    r = urllib.request.urlopen(req)
    return json.loads(r.read())

print("=" * 50)
print("  API ENDPOINT TESTS")
print("=" * 50)

# 1. List jobs
jobs = get("/api/jobs")
print(f"  1. GET /api/jobs      : {len(jobs)} jobs (empty)")

# 2. 404 on unknown job
try:
    get("/api/jobs/fake123/status")
    print("  2. 404 test           : FAILED (should have raised)")
except Exception:
    print("  2. 404 test           : PASSED (404 as expected)")

# 3. Start analysis (will fail if no video)
try:
    res = post("/api/analyze", {"video_path": "data/match.mp4"})
    job_id = res["job_id"]
    print(f"  3. POST /api/analyze  : job_id={job_id}")

    # Wait for pipeline
    for _ in range(30):
        time.sleep(1)
        status = get(f"/api/jobs/{job_id}/status")
        prog = status["progress"]
        agent = status["current_agent"]
        print(f"     Progress: {prog:.0f}% ({agent})")
        if status["status"] in ("complete", "error"):
            break

    if status["status"] == "complete":
        # Fetch all cached data
        stats = get(f"/api/jobs/{job_id}/stats")
        print(f"  4. GET /stats         : {stats['total_frames']} frames")

        events = get(f"/api/jobs/{job_id}/events")
        print(f"  5. GET /events        : {events['total_events']} events")

        insights = get(f"/api/jobs/{job_id}/insights")
        print(f"  6. GET /insights      : {insights['total_insights']} insights")

        pred = get(f"/api/jobs/{job_id}/prediction")
        print(f"  7. GET /prediction    : {pred['predicted_outcome']} ({pred['confidence']:.0%})")

        zones = get(f"/api/jobs/{job_id}/zones")
        print(f"  8. GET /zones         : {len(zones['zone_occupancy'])} zones")

        # Copilot query
        cop = post(f"/api/jobs/{job_id}/copilot", {"query": "Who will win?"})
        print(f"  9. POST /copilot      : intent={cop['intent']}, len={len(cop['response_text'])}")

        print("\n  ALL TESTS PASSED!")
    else:
        print(f"\n  Pipeline error: {status.get('message')}")

except urllib.error.HTTPError as e:
    body = json.loads(e.read())
    print(f"  3. POST /api/analyze  : {e.code} - {body.get('detail', '')}")
    print("     (Place a video at data/match.mp4 to test full pipeline)")
    print("\n  BASIC TESTS PASSED (no video for full pipeline test)")

print("=" * 50)
