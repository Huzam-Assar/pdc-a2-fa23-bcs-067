"""Make a small test batch (data/batch_test.csv) from YOUR train.txt to test the Jenkins loop.
python ec2/make_test_batch.py train.txt data/batch_test.csv 1000"""
import csv, random, sys
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "label"])
    for i in random.sample(ids, n): w.writerow([i, i.split("/")[0]])
print("wrote", n, "rows")
