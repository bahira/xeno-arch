/-!
  KernelForge Bernstein Hull Certificate (auto-generated)
  Schema: kernelforge.lean4_bernstein/1.0
  Name: exp_series_rem_deg7
  Domain: [-1/2, 1/2]
  Degree: 0 (nextra = 8, control points = 9)
  Exact bounds: [-1/9748480, 1/9748480]
  Poly SHA-256: 816ebff9b73609f47d211e340a04510f5e2a9fe20bd720a4e1c236a236362194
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

def certName : String := "exp_series_rem_deg7"
def schema : String := "kernelforge.lean4_bernstein/1.0"
def degree : Nat := 0
def nextra : Nat := 8
def polySha256 : String := "816ebff9b73609f47d211e340a04510f5e2a9fe20bd720a4e1c236a236362194"

/-- Certified domain endpoints `[u, v]`. -/
def domainLo : Rat := mkRat (-1) 2
def domainHi : Rat := mkRat 1 2

/-- Exact remainder enclosure interval `[remLo, remHi]`. -/
def remLo : Rat := mkRat (-1) 9748480
def remHi : Rat := mkRat 1 9748480

/-- Exact polynomial coefficients in ascending power basis. -/
def polyCoeffs : List Rat := [
  mkRat 0 1
]

/-- Exact Bernstein control points of degree `degree + nextra`. -/
def controlPoints : List Rat := [
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1,
  mkRat 0 1
]

/-- Exact extrema of the Bernstein control points. -/
def minControl : Rat := mkRat 0 1
def maxControl : Rat := mkRat 0 1

/-- Exact certified hull bounds: `min(B) + remLo` and `max(B) + remHi`. -/
def lowerBound : Rat := mkRat (-1) 9748480
def upperBound : Rat := mkRat 1 9748480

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
  decide (controlPoints.length = 9)

theorem enclosure_verified_eq_true : enclosure_verified = true := by
  decide

end KernelForge.BernsteinCert
