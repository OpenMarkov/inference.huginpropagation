/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.exception.*;
import org.openmarkov.core.inference.annotation.InferenceAnnotation;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.network.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Intervention;

import java.util.ArrayList;
import java.util.List;

/**
 * Create objects for Hugin algorithm inference. This class is nearly empty
 * because the algorithm is implemented in <code>HuginForest</code> construction
 * and in <code>openmarkov.inference.ClusterPropagation</code>.
 * @author marias
 * @author fjdiez
 * @version 1.0
 * @since OpenMarkov 1.0
 * @see org.openmarkov.core.model.graph
 * @see org.openmarkov.inference.heuristic.CanoMoralElimination
 * @see openmarkov.networks.EvidenceCase
 * @see openmarkov.networks.Finding
 */
@InferenceAnnotation(name = "HuginPropagation")
public class HuginPropagation extends ClusterPropagation
{
    // Constructor
    /**
     * @param probNet <code>ProbNet</code>
     * @param heuristic <code>EliminationHeuristic</code>
     * @param pNESupport <code>PNESupport</code>
     * @throws ConstraintViolationException
     * @throws NotEvaluableNetworkException
     */
    public HuginPropagation (ProbNet probNet)
        throws NotEvaluableNetworkException
    {
        super (probNet);
    }

    @Override
    public Intervention getOptimalStrategy() throws IncompatibleEvidenceException, UnexpectedInferenceException {
        return null;
    }

    // Methods
    @Override
    /** Creates a HuginForest for a Markov network having a root clique 
     *   containing all the<code>queryNodes</code>. 
     * @param markovNet <code>ProbNet</code> This Markov network will be 
     *   destroyed.
     * @param heuristic <code>EliminationHeuristic</code>
     * @param queryNodes <code>ArrayList</code> of <code>Node</code>
     * @param pNESupport <code>PNESupport</code> 
     * @return A <code>HuginForest</code> */
    protected ClusterForest createForest (ProbNet markovNet,
                                          EliminationHeuristic heuristic,
                                          List<Node> queryNodes,
                                          ArrayList<Variable> decisionVariables)
        throws ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException
    {
        return new HuginForest (markovNet, heuristic, queryNodes,decisionVariables);
    }

    @Override
    /** Creates a HuginForest from a MarkovNet having a rootClique containing
     * all the<code>queryNodes</code>. 
     * @return A <code>HuginForest</code> 
     * @param markovNet <code>ProbNet</code> This Markov network will be 
     *   destroyed.
     * @param heuristic <code>EliminationHeuristic</code> */
    protected ClusterForest createForest (ProbNet markovNet,
                                          EliminationHeuristic heuristic,
                                          ArrayList<Variable> decisionVariables)
        throws DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        return new HuginForest (markovNet, heuristic,decisionVariables);
    }

    /**
     * Creates a HuginForest for a MarkovNet.
     * @return A <code>HuginForest</code>
     * @param markovNet <code>ProbNet</code> This Markov network will be
     *            destroyed.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     */
    protected ClusterForest createForest (ProbNet markovNet,List<Variable> decisionVariables)
        throws DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        return new HuginForest (markovNet, heuristic, (ArrayList<Variable>) decisionVariables);
    }
}
