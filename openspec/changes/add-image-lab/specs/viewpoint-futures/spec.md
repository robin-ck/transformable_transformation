# Delta: viewpoint-futures

## ADDED Requirements

### Requirement: Image lab models in Futures
The models added for the Image lab (Qwen-Image-2.1-Turbo, FLUX 3 Image Klein, LLaDA-Image-Turbo, Fibo 2.0 Edit Turbo, GPT Image 2.6 Sunburst) SHALL be offered in the Futures tab's model choice, and SHALL NOT be offered as a scene's default models in the Settings dialog, because they cannot limit changes to an object or area. When an object or area is given, they SHALL be skipped and named in the status, like the restyle models. A scene setup that lists one of them as a default SHALL be read without it.

#### Scenario: Not a scene default
- **WHEN** the user opens the Settings dialog
- **THEN** "Models ticked by default" does not list Qwen-Image-2.1-Turbo, FLUX 3 Image Klein, LLaDA-Image-Turbo, Fibo 2.0 Edit Turbo or GPT Image 2.6 Sunburst

#### Scenario: Ticked in the Futures tab without a limit
- **WHEN** the user ticks FLUX 3 Image Klein in the Futures tab, types "a wooden footbridge" and clicks Make future
- **THEN** a future is made with it from the view's start image, named "FLUX 3 Klein" on its tile

#### Scenario: Ticked with an object
- **WHEN** an object to change is given and Qwen-Image-2.1-Turbo is also ticked
- **THEN** no future is started for it, and the status names it among the models that are skipped
