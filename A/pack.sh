#!/bin/bash
# pack.sh - Create a flat submission.zip excluding unnecessary files

# Clean up previous archive if exists
rm -f submission.zip

# Create flat zip archive containing only Dockerfile, solution.py, and weights/
# Exclude potential caches or temporary files
zip -r submission.zip Dockerfile solution.py weights/ -x "**/__pycache__*" -x "**/.DS_Store" -x "**/.git*"

echo "submission.zip successfully created!"
