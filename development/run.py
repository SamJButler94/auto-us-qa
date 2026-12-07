"""Prepare the complete MONAI dataset and train/evaluate the U-Net locally."""
import argparse
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accept-noncommercial",action="store_true",required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--steps",type=int,default=12500)
    p.add_argument("--device",choices=("cpu","cuda"))
    args=p.parse_args()
    if not 1<=args.workers<=61 or args.steps<1:
        p.error("Invalid worker or step count")
    subprocess.run([sys.executable,"-m","development.prepare_monai","--accept-noncommercial","--workers",str(args.workers)],check=True)
    command=[sys.executable,"-m","development.train_dropout","--steps",str(args.steps)]
    if args.device:
        command+=["--device",args.device]
    subprocess.run(command,check=True)

if __name__=="__main__":
    main()
