
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import json

API_URL = "http://127.0.0.1:5000/"

TOTAL_REQUESTS = 50
CONCURRENT_USERS = 10


def send_request():
    start_time = time.perf_counter()

    try:
        request = Request(API_URL, method="GET")
        with urlopen(request, timeout=30) as response:
            status_code = response.status
            response.read()

        elapsed = time.perf_counter() - start_time
        return status_code, elapsed

    except (URLError, HTTPError, TimeoutError) as error:
        elapsed = time.perf_counter() - start_time
        return str(error), elapsed


def run_load_test():
    print("Starting API load test...")
    print(f"Total requests: {TOTAL_REQUESTS}")
    print(f"Concurrent users: {CONCURRENT_USERS}")

    results = []
    test_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=CONCURRENT_USERS) as executor:
        futures = [
            executor.submit(send_request)
            for _ in range(TOTAL_REQUESTS)
        ]

        for future in as_completed(futures):
            results.append(future.result())

    total_time = time.perf_counter() - test_start

    successful = [
        elapsed for status, elapsed in results
        if status == 200
    ]

    failed = len(results) - len(successful)

    print("\n--- LOAD TEST RESULTS ---")
    print(f"Total requests: {len(results)}")
    print(f"Successful requests: {len(successful)}")
    print(f"Failed requests: {failed}")
    print(f"Total test duration: {total_time:.2f} seconds")

    if successful:
        print(f"Average response time: {statistics.mean(successful):.4f} seconds")
        print(f"Minimum response time: {min(successful):.4f} seconds")
        print(f"Maximum response time: {max(successful):.4f} seconds")
        print(f"Throughput: {len(successful) / total_time:.2f} requests/second")


if __name__ == "__main__":
    run_load_test()
