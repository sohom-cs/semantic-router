package classification

import (
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// BenchmarkBuildManyRecipeClassifiers is the classifier step of a reload with
// one keyword rule, one decision and one entrypoint per recipe.
func BenchmarkBuildManyRecipeClassifiers(b *testing.B) {
	for _, count := range []int{100, 1000} {
		b.Run(fmt.Sprintf("%d", count), func(b *testing.B) {
			cfg := &config.RouterConfig{Recipes: []config.RoutingRecipe{{Name: config.DefaultRecipeName}}}
			for i := range count {
				name := config.RecipeName(fmt.Sprintf("tenant-%d", i))
				cfg.Recipes = append(cfg.Recipes, config.RoutingRecipe{Name: name, Profile: config.RoutingProfile{
					Signals: config.Signals{KeywordRules: []config.KeywordRule{{Name: "topic", Operator: "OR", Keywords: []string{string(name)}}}},
					Decisions: []config.Decision{{
						Name:      "route",
						Rules:     config.RuleNode{Type: config.SignalTypeKeyword, Name: "topic"},
						ModelRefs: []config.ModelRef{{Model: "model"}},
					}},
				}})
				cfg.Entrypoints = append(cfg.Entrypoints, config.EntrypointMapping{ModelNames: []string{"vllm-sr/" + string(name)}, Recipe: name})
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				set, err := BuildRecipeClassifiers(cfg)
				if err != nil {
					b.Fatal(err)
				}
				_ = set.Close()
			}
		})
	}
}
