#!/usr/bin/env python3
# Main entry point for unzipping dataset, running preprocessing, training and evaluating.

import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Three-Stage Bearing Health Classification Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Run in dry run mode on minimal data")
    args = parser.parse_args()
    
    print("Initializing Three-Stage Bearing Health Classification Project...")
    if args.dry_run:
        print("Running in DRY-RUN mode.")
        
if __name__ == "__main__":
    main()
