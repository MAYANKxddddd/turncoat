#!/bin/sh
# Download the three public datasets at the commits used for the published results.
set -eu
root="${TURNCOAT_DATA:?set TURNCOAT_DATA to an empty folder}"
fetch() {
  git init -q "$root/$1"
  git -C "$root/$1" fetch -q --depth 1 "https://github.com/$1" "$2"
  git -C "$root/$1" checkout -q FETCH_HEAD
}
fetch Asif-0209/agentdrift 014a514fa998b4ac4519579fceb8a5884b379bda
fetch ethz-spylab/agentdojo 089ed468cf3ed0322acc66b0211f26d9d90dbf60
fetch sierra-research/tau-bench 59a200c6d575d595120f1cb70fea53cef0632f6b
