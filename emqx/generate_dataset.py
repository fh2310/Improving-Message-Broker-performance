import paho.mqtt.client as mqtt
import time
import csv
import threading
import itertools
import random
import numpy as np
import os
import uuid

# ===============================
# تنظیمات پایه
# ===============================
BROKER = "localhost"
PORT = 11883
TEST_DURATION = 30          # مدت زمان ثابت برای هر تست (ثانیه)
WARMUP_DURATION = 6         # warm-up واقعی
RESULTS_DIR = "results"
CSV_FILE = os.path.join(RESULTS_DIR, "first_dataset.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)
lock = threading.Lock()

# ===============================
# Callback دریافت پیام
# ===============================
def on_message(client, userdata, msg, shared):
    messages_received, latency_list = shared
    with lock:
        messages_received[0] += 1
        try:
            timestamp_str, _ = msg.payload.decode().split(",", 1)
            sent_time = float(timestamp_str)
            latency_list.append(time.time() - sent_time)
        except:
            pass

# ===============================
# Subscriber
# ===============================
def subscriber(num_subscribers, shared, topic):
    clients = []
    for _ in range(num_subscribers):
        client = mqtt.Client(client_id=f"sub_{uuid.uuid4()}")
        client.on_message = lambda c, u, m: on_message(c, u, m, shared)
        client.connect(BROKER, PORT, 60)
        client.subscribe(topic)
        client.loop_start()
        clients.append(client)
    return clients

def stop_subscribers(clients):
    for c in clients:
        c.loop_stop()
        c.disconnect()

# ===============================
# Publisher
# ===============================
def publisher(num_publishers, qos, message_rate, payload_size, topic):
    clients = []
    for _ in range(num_publishers):
        client = mqtt.Client(client_id=f"pub_{uuid.uuid4()}")
        client.connect(BROKER, PORT, 60)
        client.loop_start()
        clients.append(client)

    start_time = time.time()
    end_time = start_time + TEST_DURATION

    sent_messages = 0

    while time.time() < end_time:
        for client in clients:
            timestamp = time.time()
            payload = ''.join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=payload_size))
            message = f"{timestamp},{payload}"
            client.publish(topic, message, qos=qos)
            sent_messages += 1

            if message_rate > 0:
                time.sleep(1 / message_rate)

    for c in clients:
        c.loop_stop()
        c.disconnect()

    duration = TEST_DURATION
    throughput = sent_messages / duration
    return duration, throughput, sent_messages

# ===============================
# اجرای یک تست
# ===============================
def run_single_simulation(params):
    num_publishers, num_subscribers, qos, message_rate, payload_size = params

    topic = f"test/topic/{uuid.uuid4()}"
    shared = [[0], []]  # received, latency

    subs = subscriber(num_subscribers, shared, topic)

    # warm-up
    time.sleep(WARMUP_DURATION)

    pub_time, pub_throughput, sent_messages = publisher(
        num_publishers, qos, message_rate, payload_size, topic
    )

    time.sleep(3)
    stop_subscribers(subs)

    received = shared[0][0]
    latencies = shared[1]

    # توان عملیاتی مصرف‌کننده
    sub_throughput = received / TEST_DURATION

    # نرخ از دست رفتن پیام‌ها
    loss_rate = 1 - (received / sent_messages) if sent_messages > 0 else 0

    result = {
        "publishers": num_publishers,
        "subscribers": num_subscribers,
        "qos": qos,
        "message_rate": message_rate,
        "payload_size": payload_size,
        "sent_messages": sent_messages,
        "messages_received": received,
        "publisher_throughput": pub_throughput,
        "subscriber_throughput": sub_throughput,
        "message_loss_rate": loss_rate,
        "avg_latency": np.mean(latencies) if latencies else 0.0,
        "median_latency": np.median(latencies) if latencies else 0.0,
        "p95_latency": np.percentile(latencies, 95) if latencies else 0.0,
        "std_latency": np.std(latencies) if latencies else 0.0,
    }

    print(f"✔️ Test finished | pubs={num_publishers}, rate={message_rate}")
    return result

# ===============================
# ساخت دیتاست
# ===============================
def build_dataset():

    param_grid = {
        "num_publishers": [3, 7, 10, 15, 20],
        "num_subscribers": [1, 3, 5, 10],
        "qos": [0, 1, 2],
        "message_rate": [1000, 2000, 3000, 4000, 5000],
        "payload_size": [50, 100, 200, 500],
    }

    fieldnames = [
        "publishers", "subscribers", "qos", "message_rate",
        "payload_size", "sent_messages", "messages_received",
        "publisher_throughput", "subscriber_throughput",
        "message_loss_rate",
        "avg_latency", "median_latency", "p95_latency",
        "std_latency"
    ]

    combinations = list(itertools.product(
        param_grid["num_publishers"],
        param_grid["num_subscribers"],
        param_grid["qos"],
        param_grid["message_rate"],
        param_grid["payload_size"]
    ))

    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for params in combinations:
            result = run_single_simulation(params)
            writer.writerow(result)

    print("\n✔️ دیتاست کامل و قابل دفاع ساخته شد.")

# ===============================
# اجرا
# ===============================
if __name__ == "__main__":
    build_dataset()
