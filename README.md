# Copula Assisted Training

An idea I had and have worked on on and off for a while. 

The *basic idea*: by treating each parameter in a model as a time-series parameter, we can sparsify model training and infer the rest with a model. 
When the time-series model is cheaper than the backpropegation, we cheapen the training process.
The time-series model can't be expensive, and so it shoudl be statistical.
I generalise and use Copulae to model the joint distribution, and further generalise to:
- Selection,
- Distribution,
- Estimator.

Some people have explored the problem before (see document/Related Work section!) but this solution appears novel.


## AI Usage
Everywhere. 
My idea, my initial mathematics, generally AI's code.
It's not *Slop*, but some parts are slop.
I built this and used it to learn/practice/exploit clanker-coders.

## Structure

This is in three parts that shoudl be self-explainatory.

- `code`
- `document`
- `nanochat`


# Current State
Work In Progress. 

A lot of notes, and to do's. 
I also am not completely comfortable with the 
