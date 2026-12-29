package config

import (
	"fmt"
	"strings"
	"testing"
)

// manyRecipesYAML adds count recipes to the base test config, each with six
// keyword rules, a decision for each rule and an entrypoint of its own.
func manyRecipesYAML(count int) []byte {
	var recipes, entrypoints strings.Builder
	for i := range count {
		fmt.Fprintf(&recipes, "  - name: tenant-%d\n    signals:\n      keywords:\n", i)
		for rule := range 6 {
			fmt.Fprintf(&recipes, "        - {name: topic_%d, operator: OR, keywords: [\"tenant %d topic %d\"]}\n", rule, i, rule)
		}
		recipes.WriteString("    decisions:\n")
		for rule := range 6 {
			fmt.Fprintf(&recipes, "      - name: route_%d\n        priority: %d\n        rules: {operator: AND, conditions: [{type: keyword, name: topic_%d}]}\n        modelRefs: [{model: model-b}]\n", rule, rule+1, rule)
		}
		fmt.Fprintf(&entrypoints, "  - {model_names: [\"vllm-sr/tenant-%d\"], recipe: tenant-%d}\n", i, i)
	}
	return []byte(recipeTestBaseYAML + recipes.String() + "entrypoints:\n  - {model_names: [\"vllm-sr/auto\"], recipe: default, default: true}\n" + entrypoints.String())
}

// BenchmarkParseManyRecipes is the parse and validation step of a reload.
func BenchmarkParseManyRecipes(b *testing.B) {
	for _, count := range []int{100, 1000} {
		b.Run(fmt.Sprintf("%d", count), func(b *testing.B) {
			document := manyRecipesYAML(count)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := ParseYAMLBytes(document); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
