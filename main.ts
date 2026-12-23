// Longest palindromic substring length, one answer per input line.
// Entry point for Node 22; only the standard library is used.
// Input directory comes from MAKEFUN_INPUT_DIR, defaulting to /input.
// Output directory comes from MAKEFUN_OUTPUT_DIR, defaulting to /output.
// The single *.in file in the input directory is the test case.
// Its base name becomes the output file name with an .out extension.
// The output directory is created recursively before writing.
// Input text is ASCII, so byte offsets and character offsets agree.
// Lines are separated by LF; a trailing CR is stripped from each line.
// A final LF terminates the last line instead of starting a new one.
// A file without a trailing LF still has its last fragment as a line.
// An empty line has answer zero, since it holds no characters at all.
// An empty file holds no lines and produces an empty output file.
// Each answer is a plain decimal integer followed by one LF.
// At most 5000 lines are expected, each at most 20000 characters.
// A quadratic scan could need 5000 * 20000^2 comparisons: far too many.
// Manacher's algorithm answers every line in linear time instead.
// It computes two radius arrays, d1 for odd centres and d2 for even.
// d1[i] counts odd palindromes centred at i, radius included.
// So the longest odd palindrome at i has length 2 * d1[i] - 1.
// d2[i] counts even palindromes centred between i - 1 and i.
// So the longest even palindrome there has length 2 * d2[i].
// No sentinel characters are inserted into the string.
// Odd and even centres are handled by two separate passes.
// Each pass remembers the palindrome reaching furthest right.
// That reach is the pair (left, right) of its extreme indices.
// For a new centre inside the reach, its mirror centre is known.
// The mirror's radius gives a free lower bound for this centre.
// The bound is capped so the palindrome stays inside the reach.
// Expansion then only compares characters never matched before.
// Every successful comparison pushes the right reach further out.
// The reach moves at most n steps per pass, hence linear time.
// Failed comparisons cost one per centre, also linear overall.
// The best length seen across both passes is the line's answer.
// A one-character line answers 1 through d1 alone.
// A repeated-character line answers its full length.
// Alternating characters still yield long odd palindromes.
// Random text yields short palindromes but the same linear scan.
// Radii live in Int32Array buffers reused from line to line.
// Buffers grow only when a longer line than any before appears.
// Reuse avoids allocating two fresh arrays for every line.
// Character codes are read with charCodeAt for cheap comparison.
// String indexing would allocate one-character strings instead.
// The whole input file is read once as a latin1 string.
// Latin1 keeps every byte value intact for ASCII input.
// Splitting on LF yields the lines plus a final fragment.
// When the text ends with LF that fragment is empty and dropped.
// When the text is empty there are no lines at all.
// CR stripping handles CRLF files without touching inner CRs.
// Answers accumulate in an array and join once at the end.
// Joining once avoids quadratic string concatenation costs.
// The output ends with LF after the last answer, when any exist.
// Sorting input names keeps behaviour deterministic if several appear.
// Only the first *.in file is processed, per the task statement.
// Errors are left to throw: a missing input should fail loudly.
// No network, no child processes, no writes outside the output dir.
// Deterministic: same input bytes always give same output bytes.
// Memory use is linear in the longest line plus the file itself.
// The algorithm is exact; there is no sampling or approximation.
// Ties do not matter because only the length is reported.
// Substrings must be contiguous; subsequences do not count.
// Case matters: 'A' and 'a' are different characters here.
// Spaces and punctuation are ordinary characters like any other.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const inputDir: string = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outputDir: string = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// Radius buffers shared across lines; grown on demand in ensureCapacity.
// A code buffer caches char codes so expansion compares plain numbers.
let d1: Int32Array = new Int32Array(0);
let d2: Int32Array = new Int32Array(0);
let codes: Uint16Array = new Uint16Array(0);

function ensureCapacity(n: number): void {
  if (d1.length < n) {
    d1 = new Int32Array(n);
    d2 = new Int32Array(n);
    codes = new Uint16Array(n);
  }
}

// Longest palindromic substring length of s via Manacher d1/d2.
function longestPalindrome(s: string): number {
  const n: number = s.length;
  if (n === 0) return 0;
  ensureCapacity(n);
  for (let i = 0; i < n; i++) codes[i] = s.charCodeAt(i);
  let best: number = 1;

  // Odd pass: d1[i] = radius count of palindromes centred at i.
  let left: number = 0;
  let right: number = -1;
  for (let i = 0; i < n; i++) {
    let k: number = i > right ? 1 : Math.min(d1[left + right - i], right - i + 1);
    while (i - k >= 0 && i + k < n && codes[i - k] === codes[i + k]) {
      k++;
    }
    d1[i] = k;
    const len: number = 2 * k - 1;
    if (len > best) best = len;
    if (i + k - 1 > right) {
      left = i - k + 1;
      right = i + k - 1;
    }
  }

  // Whole line already palindromic, or no even length can beat best.
  const maxEven: number = n % 2 === 0 ? n : n - 1;
  if (best >= maxEven && best >= n - 1) return best;

  // Even pass: d2[i] = radius count of palindromes centred before i.
  left = 0;
  right = -1;
  for (let i = 0; i < n; i++) {
    let k: number = i > right ? 0 : Math.min(d2[left + right - i + 1], right - i + 1);
    while (i - k - 1 >= 0 && i + k < n && codes[i - k - 1] === codes[i + k]) {
      k++;
    }
    d2[i] = k;
    const len: number = 2 * k;
    if (len > best) best = len;
    if (i + k - 1 > right) {
      left = i - k;
      right = i + k - 1;
    }
  }

  return best;
}

function main(): void {
  const names: string[] = readdirSync(inputDir)
    .filter((name: string): boolean => name.endsWith(".in"))
    .sort();
  if (names.length === 0) {
    throw new Error("no .in file in input directory");
  }
  const name: string = names[0];
  const id: string = name.slice(0, -3);
  const text: string = readFileSync(join(inputDir, name), "latin1");

  let lines: string[];
  if (text.length === 0) {
    lines = [];
  } else {
    lines = text.split("\n");
    if (text.endsWith("\n")) lines.pop();
  }

  const answers: string[] = new Array<string>(lines.length);
  for (let i = 0; i < lines.length; i++) {
    let line: string = lines[i];
    if (line.endsWith("\r")) line = line.slice(0, -1);
    answers[i] = String(longestPalindrome(line));
  }

  mkdirSync(outputDir, { recursive: true });
  const out: string = answers.length === 0 ? "" : answers.join("\n") + "\n";
  writeFileSync(join(outputDir, id + ".out"), out, "latin1");
}

main();
