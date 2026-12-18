# AI Usage

To be very honest, I used Claude consistently throughout the project as an assistant, while keeping the major decisions and checks to myself. 

## On my own
I determined he research question and defined the treatment by trip destination (trips into the Congestion Relief Zone vs. trips to stations outside Manhattan). I did consult Claude on what methods are available out there for solving similar problems, as well as for explanations of the mechanisms behind the algorithms (many of which are slightly beyond my knowledge scope), after which I determined which of them, as well as what baselines and falsification checks to use, following my approved proposal.
At the end, I interpreted the results and came up with alternatives/caveats, as well as made the final conclusion. 


## Claude Involved
Writing the code: downloading data from NY Open Data, building the matrices, implementing the three lower-rank methods and the baseline, the placebo tests, and creating those wonderful figures. This includes implementing and rebuilding the 2-by-3 structure after the adjustment. 
AI also helped with checking with the numerical parameters, debugging when necessary, and implementing some numerical guardrails on the model to prevent divergence behaviors in the hard-impute (which I did not realise as an issue earlier, so Claude pointed it out to me)
Finally, AI was really helpful for formatting (not creating the contents) the Beamer slides/LaTeX report/README text, as well as organising this repository with the reproduction script.

## Checks
I inspected the the numbers in the tables and figures, and asked Claude to explain each step and check to confirm my understandings, and decided myself how to describe them. Despite not finding significant causal effect, I have been overall honest about what to report (anything is missing will be due to my lack of attention or negligence, instead of wish to cover up anything)
