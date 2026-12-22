# How to check a palindrome in a scanner label

A parcel scanner records letters, digits and separator marks. A label is a palindrome when its cleaned sequence reads the same in both directions. For this exercise, discard everything outside ASCII letters and digits, then lowercase the letters.

For example, "K7:4-7k" becomes "k747k" and passes. "K7:4-8k" fails on the second pair. An empty sequence passes by convention.

A Python implementation can compare the cleaned string with its reverse. For long labels, walk inward from both ends of the original input instead. Skip separators before comparing each pair. Stop at the first mismatch or when the two positions meet. Each position moves in one direction, so the scan takes linear time.
