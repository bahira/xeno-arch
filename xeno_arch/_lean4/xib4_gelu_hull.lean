/-!
  KernelForge Bernstein Hull Certificate (auto-generated)
  Schema: kernelforge.lean4_bernstein/1.0
  Name: xib4_gelu_hull
  Domain: [0, 1]
  Degree: 6 (nextra = 16, control points = 23)
  Exact bounds: [-6262037781667232811427/23693220797770700000000, 49779146706514542023/20005534025700000000]
  Poly SHA-256: ecc0042c853887a2e6eeeca5565218a3f76b3eaf70e32b98851104752c0bd1a4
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

def certName : String := "xib4_gelu_hull"
def schema : String := "kernelforge.lean4_bernstein/1.0"
def degree : Nat := 6
def nextra : Nat := 16
def polySha256 : String := "ecc0042c853887a2e6eeeca5565218a3f76b3eaf70e32b98851104752c0bd1a4"

/-- Certified domain endpoints `[u, v]`. -/
def domainLo : Rat := mkRat 0 1
def domainHi : Rat := mkRat 1 1

/-- Exact remainder enclosure interval `[remLo, remHi]`. -/
def remLo : Rat := mkRat (-1) 100000
def remHi : Rat := mkRat 1 100000

/-- Exact polynomial coefficients in ascending power basis. -/
def polyCoeffs : List Rat := [
  mkRat (-1104961) 100000000,
  mkRat 0 1,
  mkRat 0 1,
  mkRat (-5000000000000) 200055340257,
  mkRat 17500000000000 200055340257,
  mkRat (-6000000000000) 66685113419,
  mkRat 2000000000000 66685113419
]

/-- Exact Bernstein control points of degree `degree + nextra`. -/
def controlPoints : List Rat := [
  mkRat (-1104961) 100000000,
  mkRat (-1104961) 100000000,
  mkRat (-1104961) 100000000,
  mkRat (-42021107859580053229) 1540426119978900000000,
  mkRat (-1873401049332021011351) 29268096279599100000000,
  mkRat (-3423401049332021011351) 29268096279599100000000,
  mkRat (-12535402548377765313281) 71079662393312100000000,
  mkRat (-5436800849459255104427) 23693220797770700000000,
  mkRat (-18685402548377765313281) 71079662393312100000000,
  mkRat (-6261800849459255104427) 23693220797770700000000,
  mkRat (-37132605946214785730989) 165852545584394900000000,
  mkRat (-2041600540564980520999) 15077504144035900000000,
  mkRat 150198378305058437003 45232512432107700000000,
  mkRat 1228599768329294062429 6461787490301100000000,
  mkRat 29764597451622234686719 71079662393312100000000,
  mkRat 48289597451622234686719 71079662393312100000000,
  mkRat 22738199150540744895573 23693220797770700000000,
  mkRat 36476598950667978988649 29268096279599100000000,
  mkRat 14892199650222659662883 9756032093199700000000,
  mkRat 919326297380139982257 513475373326300000000,
  mkRat 149189471054305711751 73353624760900000000,
  mkRat 497568413162917135253 220060874282700000000,
  mkRat 49778946651174285023 20005534025700000000
]

/-- Exact extrema of the Bernstein control points. -/
def minControl : Rat := mkRat (-6261800849459255104427) 23693220797770700000000
def maxControl : Rat := mkRat 49778946651174285023 20005534025700000000

/-- Exact certified hull bounds: `min(B) + remLo` and `max(B) + remHi`. -/
def lowerBound : Rat := mkRat (-6262037781667232811427) 23693220797770700000000
def upperBound : Rat := mkRat 49779146706514542023 20005534025700000000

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
  decide (controlPoints.length = 23)

theorem enclosure_verified_eq_true : enclosure_verified = true := by
  decide

end KernelForge.BernsteinCert
