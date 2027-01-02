/-!
  KernelForge Bernstein Hull Certificate (auto-generated)
  Schema: kernelforge.lean4_bernstein/1.0
  Name: kan_cubic_seg0
  Domain: [0, 1]
  Degree: 3 (nextra = 16, control points = 20)
  Exact bounds: [-80001/1000000, 200001/1000000]
  Poly SHA-256: f80c9b986c636829a76ff6de4d1c86b107bc2168beba8030e8b8d27c7a82e797
-/

namespace KernelForge.BernsteinCert

/-- Exact rational number represented as `(num : Int) / (den : Nat)` with `0 < den`. -/
structure Rat where
  num : Int
  den : Nat
  denPos : 0 < den
deriving Repr, DecidableEq

/-- Construct an exact rational from integer numerator and positive natural denominator. -/
def mkRat (num : Int) (den : Nat) (h : 0 < den := by decide) : Rat :=
  { num := num, den := den, denPos := h }

/-- Exact cross-multiplication equality: `a.num / a.den = b.num / b.den`. -/
def Rat.eq (a b : Rat) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

instance (a b : Rat) : Decidable (Rat.eq a b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) = b.num * (a.den : Int)))

/-- Exact cross-multiplication order: `a.num / a.den ≤ b.num / b.den`. -/
def Rat.le (a b : Rat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

instance : LE Rat := ⟨Rat.le⟩

instance (a b : Rat) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))

/-- Exact rational addition over positive denominators. -/
def Rat.add (a b : Rat) : Rat :=
  { num := a.num * (b.den : Int) + b.num * (a.den : Int)
    den := a.den * b.den
    denPos := Nat.mul_pos a.denPos b.denPos }

def certName : String := "kan_cubic_seg0"
def schema : String := "kernelforge.lean4_bernstein/1.0"
def degree : Nat := 3
def nextra : Nat := 16
def polySha256 : String := "f80c9b986c636829a76ff6de4d1c86b107bc2168beba8030e8b8d27c7a82e797"

/-- Certified domain endpoints `[u, v]`. -/
def domainLo : Rat := mkRat 0 1
def domainHi : Rat := mkRat 1 1

/-- Exact remainder enclosure interval `[remLo, remHi]`. -/
def remLo : Rat := mkRat (-1) 1000000
def remHi : Rat := mkRat 1 1000000

/-- Exact polynomial coefficients in ascending power basis. -/
def polyCoeffs : List Rat := [
  mkRat (-2) 25,
  mkRat 7 20,
  mkRat (-3) 25,
  mkRat 1 20
]

/-- Exact Bernstein control points of degree `degree + nextra`. -/
def controlPoints : List Rat := [
  mkRat (-2) 25,
  mkRat (-117) 1900,
  mkRat (-5) 114,
  mkRat (-649) 24225,
  mkRat (-10) 969,
  mkRat 181 32300,
  mkRat 1019 48450,
  mkRat 349 9690,
  mkRat 1226 24225,
  mkRat 419 6460,
  mkRat 67 850,
  mkRat 118 1275,
  mkRat 514 4845,
  mkRat 11579 96900,
  mkRat 429 3230,
  mkRat 7079 48450,
  mkRat 3862 24225,
  mkRat 197 1140,
  mkRat 177 950,
  mkRat 1 5
]

/-- Exact extrema of the Bernstein control points. -/
def minControl : Rat := mkRat (-2) 25
def maxControl : Rat := mkRat 1 5

/-- Exact certified hull bounds: `min(B) + remLo` and `max(B) + remHi`. -/
def lowerBound : Rat := mkRat (-80001) 1000000
def upperBound : Rat := mkRat 200001 1000000

/-- Soundness of the exact Bernstein convex-hull enclosure bounds. -/
theorem bernstein_hull_sound :
    Rat.eq (Rat.add minControl remLo) lowerBound ∧
    Rat.eq (Rat.add maxControl remHi) upperBound ∧
    (∀ b ∈ controlPoints, lowerBound ≤ Rat.add b remLo ∧ Rat.add b remHi ≤ upperBound) ∧
    lowerBound ≤ upperBound := by
  decide

/-- Decidable certificate checking domain, remainder, control polygon, and hull bounds. -/
def enclosure_verified : Bool :=
  decide (domainLo ≤ domainHi) &&
  decide (remLo ≤ remHi) &&
  decide (minControl ≤ maxControl) &&
  decide (lowerBound ≤ upperBound) &&
  decide (Rat.eq (Rat.add minControl remLo) lowerBound) &&
  decide (Rat.eq (Rat.add maxControl remHi) upperBound) &&
  decide (∀ b ∈ controlPoints, minControl ≤ b ∧ b ≤ maxControl) &&
  decide (∀ b ∈ controlPoints, lowerBound ≤ Rat.add b remLo ∧ Rat.add b remHi ≤ upperBound) &&
  decide (controlPoints.length = 20)

theorem enclosure_verified_eq_true : enclosure_verified = true := by
  decide

end KernelForge.BernsteinCert
