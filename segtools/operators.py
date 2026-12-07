"""
A module to help interpret strings of operators
"""

import numpy as np

OPERATORS = {'|': np.logical_or,
             '&': np.logical_and,
             '-': lambda a1, a2: np.logical_and(a1, np.logical_not(a2)),
             '^': np.logical_xor}

SYMBOLS = list(OPERATORS) + ['(', ')']

def process(string, data):
    """
    Interpret a string and apply operators to data.

    Anything not considered an operator or a bracket will be used to look up the
    data dictionary for values. Operators are applied left to right, without
    preference, unless brackets are used.

    Parameters
    ----------
    string : str
        The operation string
    data : dict
        The data lookup dictionary

    Returns
    -------
    object
        The result of applying the operations
    """

    for symb in SYMBOLS:
        if symb in string:
            break
    else:
        # No symbols in string - retreive the data
        if string[0] == '!':
            return np.logical_not(data[string[1:]])
        else:
            return data[string]
    
    # Check on incomplete statements
    if string[-1] in OPERATORS.keys():
        raise Exception('Incomplete statement found in "{}"'.format(string))

    queue = []
    brackets = 0
    buff = ''

    def append_data(exp):
        if len(exp) == 0:
            return
        if len(queue) > 0 and not callable(queue[-1]):
            tpl = 'no operator before "{}" in expression "{}"'
            raise Exception(tpl.format(exp, string))
        queue.append(process(exp, data))

    for char in string:

        if char == '(':
            brackets += 1
            if brackets == 1:
                continue

        elif char == ')':
            brackets -= 1
            if brackets < 0:
                raise Exception('unbalanced brackets in "{}"'.format(string))
            if brackets == 0:
                append_data(buff)
                buff = ''
                continue
        
        if char in OPERATORS and brackets == 0:
            append_data(buff)
            buff = ''

            # Get operator
            queue.append(OPERATORS[char])
        
        else:
            buff += char

    # Add last part
    append_data(buff)

    if brackets > 0:
        print('WARNING: unclosed brackets in "{}"'.format(string))

    # Flatten queue and return
    while len(queue) > 1:
        queue = [queue[1](queue[0], queue[2])] + queue[3:]

    return queue[0]
