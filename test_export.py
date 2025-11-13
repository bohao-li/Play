#!/usr/bin/env python3
# pyre-strict

"""
Demo showing how torch.cond works for export with data-dependent control flow.
This illustrates the same pattern we used in LookupPostProcessModule.
"""

import torch
from torch import nn
from torch.export import export


class BadModel(nn.Module):
    """This will FAIL to export due to data-dependent control flow."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Boolean indexing creates symbolic dimension
        mask = x > 0
        filtered = x[mask]  # Shape becomes [u0] - symbolic!

        # This fails: can't evaluate if u0 != 0
        if filtered.size(0) != 0:
            return filtered * 2
        else:
            return torch.zeros(1)


class GoodModel(nn.Module):
    """
    This WORKS with export using torch.cond.
    
    Key pattern: This matches what we did in LookupPostProcessModule.
    We filter data, then apply conditional logic based on the filtered result.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Boolean indexing creates symbolic dimension
        mask = x > 0
        filtered = x[mask]  # Shape becomes [u0] - symbolic!

        # Step 2: Conditional transformation using torch.cond
        # This is where regular 'if' would fail, but torch.cond works
        def _apply_transform(data: torch.Tensor) -> torch.Tensor:
            # True branch: apply transformation
            return data * 2

        def _no_transform(data: torch.Tensor) -> torch.Tensor:
            # False branch: must return same shape, so clone
            # This prevents aliasing which torch.cond doesn't allow
            return data.clone()

        transformed = torch.cond(
            filtered.size(0) != 0,  # Symbolic condition: is u0 != 0?
            _apply_transform,
            _no_transform,
            (filtered,),
        )
        
        # Step 3: Return the result
        return transformed


def demo_bad_model() -> None:
    """Show that BadModel fails to export."""
    print("=" * 80)
    print("Testing BadModel (regular if statement)...")
    print("=" * 80)

    model = BadModel()
    example_input = (torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0]),)

    try:
        exported = export(model, example_input)
        print("✅ Export succeeded (unexpected!)")
    except Exception as e:
        print(f"❌ Export failed (expected):")
        print(f"   Error type: {type(e).__name__}")
        print(f"   Message: {str(e)[:200]}...")
        print()


def demo_good_model() -> None:
    """Show that GoodModel exports successfully and examine the graph."""
    print("=" * 80)
    print("Testing GoodModel (torch.cond)...")
    print("=" * 80)

    model = GoodModel()
    example_input = (torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0]),)

    try:
        exported = export(model, example_input)
        print("✅ Export succeeded!")
        print()

        # Show the exported graph structure
        print("-" * 80)
        print("EXPORTED GRAPH STRUCTURE:")
        print("-" * 80)
        print(exported.graph)
        print()

        # Show what happens with actual execution
        print("-" * 80)
        print("RUNTIME EXECUTION:")
        print("-" * 80)

        # Test case 1: Input with positive values (non-empty after filtering)
        test_input1 = torch.tensor([1.0, -2.0, 3.0])
        print(f"Input: {test_input1}")
        print(f"Output: {exported.module()(test_input1)}")
        print(f"Expected: filtered positive values * 2 = {test_input1[test_input1 > 0] * 2}")
        print()

        # Test case 2: Input with no positive values (empty after filtering)
        test_input2 = torch.tensor([-1.0, -2.0, -3.0])
        print(f"Input: {test_input2}")
        print(f"Output: {exported.module()(test_input2)}")
        print(f"Expected: zeros (since no positive values)")
        print()

    except Exception as e:
        print(f"❌ Export failed (unexpected!):")
        print(f"   Error: {e}")


def main() -> None:
    print("\n")
    print("=" * 80)
    print("TORCH.COND EXPORT DEMONSTRATION")
    print("=" * 80)
    print()
    print("This demo shows:")
    print("1. How boolean indexing creates symbolic dimensions")
    print("2. Why regular 'if' statements fail with symbolic dimensions")
    print("3. How torch.cond handles data-dependent control flow")
    print("4. What the exported graph looks like")
    print()

    # demo_bad_model()
    demo_good_model()

    print("=" * 80)
    print("KEY INSIGHTS:")
    print("=" * 80)
    print("• Boolean indexing (x[mask]) creates symbolic dimensions (e.g., [u0])")
    print("• Regular 'if' statements can't evaluate symbolic conditions at trace time")
    print("• torch.cond traces BOTH branches into the graph")
    print("• The exported graph contains a 'cond' operator with two subgraphs")
    print("• At runtime, the condition is evaluated and the correct branch executes")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()
