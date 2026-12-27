"""The quick tests, plus a check that nothing solved before is lost.   quick.py [--accept]

Solves the outside "dev" problems of every type and compares with the last accepted result."""
import json
import subprocess
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def main():
    import test_steps, test_bare, test_choice, test_closed, test_diffeq, test_double, test_formulas, test_gaps, test_help, test_inequalities, test_integration, test_maps, test_maxima, test_numbers, test_plot, test_polish, test_quad, test_random_vector, test_reader, test_regions, test_scope, test_series_commands, test_server, test_shared, test_systems, test_trial, test_types, test_vector, test_worked, test_wrong, test_wrong_more, test_ranges, test_printing, test_phrases, test_exact, test_curves, test_tangents, test_diffs, test_domain, test_monotone, test_clock
    for m, names in ((test_reader, ['test']), (test_types, ['test']), (test_quad, ['test_known', 'test_divergent', 'test_rotated']), (test_wrong, ['test_jump', 'test_repair', 'test_letter']),
                     (test_maxima, ['test', 'test_orphans']), (test_plot, ['test']), (test_trial, ['test', 'test_damaged']), (test_choice, ['test']), (test_closed, ['test', 'test_finite', 'test_waves', 'test_powers', 'test_routes', 'test_declined', 'test_slow_sums']), (test_polish, ['test', 'test_damaged', 'test_steps', 'test_mixed']), (test_worked, ['test', 'test_known', 'test_every_k', 'test_laplace_rules', 'test_pieces_along_k', 'test_transform_routes']), (test_systems, ['test', 'test_answers', 'test_random']), (test_numbers, ['test_equations', 'test_systems', 'test_differential']), (test_scope, ['test_reading', 'test_conditions', 'test_cases', 'test_lost', 'test_growing']), (test_inequalities, ['test_random', 'test_letters', 'test_holes', 'test_refused']), (test_bare, ['test', 'test_values']), (test_diffeq, ['test_steps', 'test_order', 'test_fields', 'test_sides', 'test_worked']), (test_steps, ['test_known', 'test_diffeq', 'test_damaged', 'test_general']), (test_series_commands, ['test_read', 'test_tests', 'test_products', 'test_intervals', 'test_first_terms', 'test_series_in_x', 'test_complex', 'test_powerseries', 'test_approx', 'test_series2', 'test_fourier_nested', 'test_fouriervalue', 'test_fourier']), (test_integration, ['test_rules', 'test_pieces', 'test_logs', 'test_substitutions', 'test_bare_regions']), (test_double, ['test_read', 'test_numbers', 'test_hard', 'test_regions', 'test_wrong']), (test_regions, ['test_read', 'test_random', 'test_numbers', 'test_shaded']), (test_gaps, ['test_equations', 'test_limits', 'test_sets', 'test_waves']), (test_vector, ['test_read', 'test_fields', 'test_coordinates', 'test_extrema', 'test_letters', 'test_integrals']), (test_maps, ['test_read', 'test_contours', 'test_edges', 'test_answers']), (test_random_vector, ['test_regions', 'test_points', 'test_fields', 'test_edges']), (test_shared, ['test_reader', 'test_functions', 'test_wrong', 'test_isolated', 'test_cancelled']), (test_formulas, ['test', 'test_format', 'test_exercises', 'test_pages', 'test_written']), (test_server, ['main']), (test_help, ['main']), (test_wrong_more, ['quick']), (test_ranges, ['test', 'test_reading', 'test_jumps', 'test_joined', 'test_pieces_indefinite', 'test_steps_and_periods']), (test_printing, ['test']), (test_phrases, ['test']), (test_exact, ['test_methods', 'test_implicit_check', 'test_steps']), (test_curves, ['test_values', 'test_wrong_refused', 'test_messages', 'test_words', 'test_pages']), (test_tangents, ['test_values', 'test_multiples', 'test_wrong_refused', 'test_messages', 'test_words', 'test_pages']), (test_diffs, ['test_values', 'test_plain_kept', 'test_several', 'test_messages']), (test_domain, ['test_values', 'test_wrong_refused', 'test_letters', 'test_plane', 'test_plane_wrong', 'test_messages']), (test_monotone, ['test_values', 'test_wrong_refused', 'test_letters', 'test_messages']), (test_clock, ['test', 'test_integrator'])):
        for n in names:
            getattr(m, n)()
        print('passed', m.__name__, flush=True)
    from gr import extras
    from gr.paths import DATA
    for h in extras.hooks('quick'):                 # the extra engines' own tests
        h()
    (DATA / 'results').mkdir(parents=True, exist_ok=True)
    now = {}
    for which in ('outside', 'outside-indefinite', 'outside-sums', 'outside-transforms', 'outside-everyday', 'outside-ode', 'outside-matrix'):
        subprocess.run([sys.executable, str(HERE / 'run_solving.py'), which, 'dev'], check=True, stdout=subprocess.DEVNULL)
        rows = json.loads((DATA / ('results/%s-dev-all.json' % which)).read_text(encoding='utf-8'))
        now.update({r['text']: r['ok'] for r in rows})
        print(sum(r['ok'] for r in rows), 'of', len(rows), which, 'problems solved', flush=True)
    base = HERE / 'solved.json'
    old = json.loads(base.read_text(encoding='utf-8')) if base.exists() else []
    lost = [t for t in old if not now.get(t)]
    if '--accept' in sys.argv:
        base.write_text(json.dumps(sorted(t for t, ok in now.items() if ok), indent=1) + '\n', encoding='utf-8')
    if lost:
        sys.exit('NO LONGER SOLVED:\n' + '\n'.join(lost))
    print('all quick tests passed')


if __name__ == '__main__':
    main()
