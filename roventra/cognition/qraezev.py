"""Complete Qraezev cognitive decision and evolution pipeline (M4.12-M4.16, M5.1-M5.13)."""

from __future__ import annotations

from roventra.cognition.curiosity import CuriosityEngine
from roventra.cognition.decision import DecisionEngine
from roventra.cognition.evolution import EvolutionEngine
from roventra.cognition.experience import ExperienceEngine, ExperienceEvaluation
from roventra.cognition.failure_memory import (
    FailureBrainMemory,
    FailureSignature,
    extract_failure_signature,
)
from roventra.cognition.generalization import ExperienceGeneralizer
from roventra.cognition.imagination import ImaginationEngine
from roventra.cognition.questioning import QuestioningEngine
from roventra.core.cognition import (
    CognitiveArchitecture,
    CognitiveDecision,
    CognitiveInput,
    ImaginedOutcome,
)
from roventra.core.memory import OutcomeRecord
from roventra.memory.episodic import EpisodicMemory


class QraezevBrain(CognitiveArchitecture):
    """Integrates Curiosity, Questioning, Imagination, Decision, Experience, and Evolution."""

    def __init__(
        self,
        curiosity: CuriosityEngine | None = None,
        questioning: QuestioningEngine | None = None,
        imagination: ImaginationEngine | None = None,
        decision: DecisionEngine | None = None,
        experience: ExperienceEngine | None = None,
        evolution: EvolutionEngine | None = None,
        generalizer: ExperienceGeneralizer | None = None,
    ) -> None:
        self.curiosity: CuriosityEngine = curiosity or CuriosityEngine()
        self.questioning: QuestioningEngine = questioning or QuestioningEngine()
        self.imagination: ImaginationEngine = imagination or ImaginationEngine()
        self.decision: DecisionEngine = decision or DecisionEngine()
        self.experience: ExperienceEngine = experience or ExperienceEngine()
        self.evolution: EvolutionEngine = evolution or EvolutionEngine()
        self.generalizer: ExperienceGeneralizer = generalizer or ExperienceGeneralizer()
        self.failure_memory: FailureBrainMemory = FailureBrainMemory()
        self.persisted_experience_nodes: list[dict] = []
        self._needs_problem_solution: bool = False
        self._pending_failure: FailureSignature | None = None
        self._pending_helpers: tuple[str, ...] = ()

    def mark_problem_encountered(self) -> None:
        """Flag that the robot encountered a problem (stuck/dead-end) awaiting solution."""
        self._needs_problem_solution = True

    @property
    def action_preferences(self) -> dict[str, float]:
        """Expose current learned action preferences."""
        return self.evolution.action_preferences

    def step(self, cognitive_input: CognitiveInput) -> CognitiveDecision:
        """Run Question -> Imagine -> Decide using current perception, memory, and evolution."""
        curiosity_signal = self.curiosity.evaluate(cognitive_input)
        questions = self.questioning.generate_questions(
            cognitive_input, curiosity_signal
        )
        candidates = self.imagination.imagine_all(
            cognitive_input,
            questions,
            progress_biases=self.evolution.progress_bias,
            clearance_biases=self.evolution.clearance_bias,
        )
        merged_preferences = dict(self.evolution.action_preferences)
        for name, bias in self.generalizer.generalized_biases(
            cognitive_input.observation
        ).items():
            merged_preferences[name] = merged_preferences.get(name, 0.0) + bias

        # If recovering from a failure, try ML-generalized solution from top-5 + connected DAG nodes.
        if self._pending_failure is not None:
            gen = self.failure_memory.generalize_solution_ml(
                self._pending_failure, top_k=5
            )
            if gen is not None:
                gen_action, helper_ids = gen
                self._pending_helpers = helper_ids
                gen_imagined = self.imagination.predict_outcome(
                    cognitive_input, gen_action
                )
                return CognitiveDecision(
                    selected_action=gen_action,
                    expected_outcome=gen_imagined,
                    curiosity=curiosity_signal,
                    questions=questions,
                    candidates_evaluated=candidates + (gen_imagined,),
                )

        chosen = self.decision.select_action(
            candidates,
            curiosity_signal,
            action_preferences=merged_preferences,
        )

        return CognitiveDecision(
            selected_action=chosen.action,
            expected_outcome=chosen,
            curiosity=curiosity_signal,
            questions=questions,
            candidates_evaluated=candidates,
        )

    def learn(
        self,
        cognitive_input: CognitiveInput,
        decision: CognitiveDecision,
        actual_outcome: OutcomeRecord,
        episodic_memory: EpisodicMemory | None = None,
        is_human_demo: bool = False,
        solved_goal: bool = False,
    ) -> ExperienceEvaluation | None:
        """Save only failures, human-taught solutions, and self-solved breakthroughs."""
        is_failure = actual_outcome.collided or (actual_outcome.progress_score <= 0.0)
        is_self_solved = (self._needs_problem_solution and not is_failure) or solved_goal

        if not (is_failure or is_human_demo or is_self_solved):
            return None

        if is_failure:
            self._needs_problem_solution = True
            if self._pending_failure is None:
                self._pending_failure = extract_failure_signature(
                    cognitive_input.observation,
                    decision.selected_action.action_name,
                )
                self._pending_helpers = ()
        else:
            self._needs_problem_solution = False
            fail_sig = self._pending_failure or extract_failure_signature(
                cognitive_input.observation,
                decision.selected_action.action_name,
            )
            self.failure_memory.record_solved_failure(
                failure=fail_sig,
                solution_action=decision.selected_action,
                outcome=actual_outcome,
                source="human" if is_human_demo else "brain",
                helper_node_ids=self._pending_helpers if not is_human_demo else (),
                timestamp=cognitive_input.observation.timestamp,
            )
            self._pending_failure = None
            self._pending_helpers = ()

        evaluation = self.experience.evaluate_interaction(
            predicted=decision.expected_outcome,
            actual=actual_outcome,
            place_id=cognitive_input.current_place_id,
            timestamp=cognitive_input.observation.timestamp,
        )
        self.generalizer.record_experience(
            observation=cognitive_input.observation,
            action_name=decision.selected_action.action_name,
            outcome=actual_outcome,
            is_human_demo=is_human_demo,
        )
        summary = self.experience.analyze()
        related_ids = tuple(
            ep.episode_id
            for ep in cognitive_input.similar_episodes
            if ep.action.action_name == decision.selected_action.action_name
        )
        self.evolution.evolve(
            evaluation=evaluation,
            summary=summary,
            episodic_memory=episodic_memory,
            related_episode_ids=related_ids,
        )
        return evaluation
