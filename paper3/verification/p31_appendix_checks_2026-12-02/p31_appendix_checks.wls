(* P31 Grain Paper 3, an earlier run: re-derive the ChatGPT return items F01-F06, F08, F10, C1, C2.
   Each line prints a label and True for the claim; each CONTROL line must print False. *)
p[l_, v_] := Print[l, ": ", v];
(* F01 acquisition cost derivative and its positivity for t>0 *)
cc = bb + s (n0 - 1 - d Exp[-q s]);
p["F01 derivative identity", FullSimplify[D[cc, s] == n0 - 1 - d Exp[-q s] (1 - q s)]];
p["F01 positive for s>0, 0<=d<=n0-1, n0>1, q>0", Resolve[ForAll[{n0, d, q, s}, n0 > 1 && 0 <= d <= n0 - 1 && q > 0 && s > 0, n0 - 1 - d Exp[-q s] (1 - q s) > 0], Reals]];
p["F01 CONTROL derivative positive at s=0 when d=n0-1 (whole word)", (n0 - 1 - d Exp[-q s] (1 - q s) /. {s -> 0, d -> n0 - 1}) > 0 // Simplify];
(* F02 certificate: max of s Exp[-q s] on s>=0 is 1/(E q) *)
p["F02 peak value", MaxValue[{s Exp[-q s], s >= 0}, s, Assumptions -> q > 0] == 1/(E q) // Simplify[#, q > 0] &];
fine[x_] := 1/100 + 4 x; word[x_] := 1 + 4 x (1 - Exp[-x]);
p["F02 example fine,word,fine at 0,1/2,3 all under 13", fine[0] < word[0] && word[1/2] < fine[1/2] && fine[3] < word[3] && fine[3] < 13];
p["F02 CONTROL acquisition off: fine chosen again at 3", fine[3] < 1];
(* F03 gap = minimum regret on the closed quadrant, example (2,1,0),(6/5,2,0),(0,3,0) *)
gap = 6/5 - MinValue[{2 a + 6/5 b, a >= 0 && b >= 0 && c >= 0 && a + b + c == 1 && a + 2 b + 3 c <= 2}, {a, b, c}];
reg = MinValue[{r, l >= 0 && r >= l - 4/5 && r >= 0 && r >= 6/5 - l}, {r, l}];
p["F03 gap 1/5 and regret 1/5", gap == 1/5 && reg == 1/5];
p["F03 CONTROL perturbed gap still positive", (6/5 - 1/10) - ((2 + 1/10)/2 + (1/10)/2) > 0];
(* F05 fixed-count bound *)
p["F05 accuracy>=1-e iff t/n-1 <= -Log[1-e]/(n-1)", Resolve[ForAll[{n, e, x}, n > 1 && 0 < e < 1 && x >= 0, Equivalent[Exp[-(n - 1) x] >= 1 - e, x <= -Log[1 - e]/(n - 1)]], Reals]];
p["F05 n=2, 1% accuracy loss: max slowdown", N[-Log[1 - 1/100]/(2 - 1), 6]];
p["F05 CONTROL n=2, x=1 meets 99% accuracy", Exp[-1] >= 99/100];
(* F06 n*H over-counts joint uncertainty: two copies of one fair bit *)
H2[ps_] := -Total[# Log[2, #] & /@ ps];
p["F06 charge 2 bits vs joint 1 bit", 2 H2[{1/2, 1/2}] == 2 && H2[{1/2, 1/2}] == 1];
p["F06 CONTROL charge equals joint for repeated bit", 2 H2[{1/2, 1/2}] == H2[{1/2, 1/2}]];
(* F08 shifting cost alone changes the classifier; shifting both does not *)
p["F08 joint shift invariant", Resolve[ForAll[{c, t, k}, Equivalent[c > t, c + k > t + k]], Reals]];
p["F08 CONTROL cost-only shift preserves failure at s=3/2", Equivalent[3/2 > 1, 3/2 - 3/4 > 1]];
(* F10 non-finite menu: B_k=1-1/k, A_k=1/k^2, tau=1 affordable at every s *)
p["F10 witness k>s below 1", Resolve[ForAll[{s, k}, s >= 0 && k > s && k >= 1, 1 - 1/k + s/k^2 < 1], Reals]];
p["F10 CONTROL witness exceeds 1 at s=3,k=4", 1 - 1/4 + 3/16 > 1];
(* C1 Jensen: mean of accuracy vs accuracy at mean count *)
p["C1 counts 1 and 101 (99:1), x=1: arithmetic, mean-count", N[{99/100 + Exp[-100]/100, Exp[-1]}, 9]];
p["C1 strict convexity", FullSimplify[D[Exp[-x (k - 1)], {k, 2}] == x^2 Exp[-x (k - 1)]]];
p["C1 CONTROL arithmetic equals mean-count", 99/100 + Exp[-100]/100 == Exp[-1]];
(* C2 restricted band regret: target (0,2,0) vs (1,1,0) *)
p["C2 unrestricted 0, band [2,3] 1", MinValue[{r, l >= 0 && r >= 0 && r >= l - 1}, {r, l}] == 0 && MinValue[{r, 2 <= l <= 3 && r >= 0 && r >= l - 1}, {r, l}] == 1];
p["C2 CONTROL selected somewhere in (1,2]", Resolve[Exists[l, 1 < l <= 2 && l - 1 <= 0], Reals]];
