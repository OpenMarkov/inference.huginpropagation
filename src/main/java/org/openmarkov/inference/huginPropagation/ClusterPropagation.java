/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import java.util.ArrayList;
import java.util.HashMap;

import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.CanNotDoEditException;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.DoEditException;
import org.openmarkov.core.exception.IncompatibleEvidenceException;
import org.openmarkov.core.exception.InvalidStateException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.NormalizeNullVectorException;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.exception.NotEvaluableNetworkException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.inference.InferenceOptions;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.graph.Node;
import org.openmarkov.core.model.network.EvidenceCase;
import org.openmarkov.core.model.network.Finding;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.UtilMarkovNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.EvidencePotentials;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.core.model.network.type.BayesianNetworkType;
import org.openmarkov.inference.heuristic.simpleElimination.SimpleElimination;

/**
 * This abstract class defines the basic operations to create a
 * <code>ClusterForest</code> given a <code>ProbNet</code> and to obtain the
 * individual and join probabilities of a set of variables.
 * @author marias
 * @author fjdiez
 * @version 1.0
 * @since OpenMarkov 1.0
 */
public abstract class ClusterPropagation extends InferenceAlgorithm
{
    @Override
    public boolean isEvaluable (ProbNet probNet)
    {
        return probNet.getNetworkType ().equals (BayesianNetworkType.getUniqueInstance ());
    }

    @Override
    public HashMap<Variable, Potential> getOptimizedPolicies ()
        throws NotEnoughMemoryException,
        IncompatibleEvidenceException
    {
        // TODO Auto-generated method stub
        return null;
    }

    @Override
    public TablePotential getGlobalUtility ()
        throws NotEnoughMemoryException,
        IncompatibleEvidenceException
    {
        // TODO Auto-generated method stub
        return null;
    }

    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities ()
        throws NotEnoughMemoryException,
        IncompatibleEvidenceException
    {
        ArrayList<Variable> variablesOfInterest = probNet.getVariables ();
        HashMap<Variable, TablePotential> probs = null;
        try
        {
            probs = individualProbabilities (variablesOfInterest);
        }
        catch (DoEditException | NonProjectablePotentialException | WrongCriterionException e)
        {
            // TODO Auto-generated catch block
            e.printStackTrace ();
        }
        return probs;
    }

    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities (ArrayList<Variable> variablesOfInterest)
        throws NotEnoughMemoryException,
        IncompatibleEvidenceException
    {
        HashMap<Variable, TablePotential> probs = null;
        try
        {
            probs = individualProbabilities (variablesOfInterest);
        }
        catch (DoEditException | NonProjectablePotentialException | WrongCriterionException e)
        {
            // TODO Auto-generated catch block
            e.printStackTrace ();
        }
        return probs;
    }

    @Override
    public TablePotential getJointProbability (ArrayList<Variable> variables)
        throws NotEnoughMemoryException,
        IncompatibleEvidenceException
    {
        EvidenceCase evidence = null;
        try
        {
            evidence = joinPreAndPostResolutionEvidence ();
        }
        catch (IncompatibleEvidenceException e1)
        {
            // TODO Auto-generated catch block
            e1.printStackTrace ();
        }        
        TablePotential jointProbability = null;
        try
        {
            jointProbability  = (TablePotential)getJointProbability (variables, evidence, null);
        }
        catch (ConstraintViolationException | CanNotDoEditException
                | NonProjectablePotentialException | WrongCriterionException | DoEditException e)
        {
            e.printStackTrace();
        }
        
        return jointProbability;
    }
    // Attributes
    protected ClusterForest        clusterForest;
    /** Indicates next node to eliminate when compiling the net. */
    protected EliminationHeuristic heuristic;
    protected boolean              netCompiled;
    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm: 0 No storage; 1 Medium storage = up going messages 2 Maximum
     * storage = up going messages and posterior potentials.
     */
    protected int                  storageLevel = 1;

    // Constructor
    /**
     * @param probNet <code>ProbNet</code>.
     * @throws ConstraintViolationException
     * @throws NotEvaluableNetworkException
     */
    public ClusterPropagation (ProbNet probNet)
        throws ConstraintViolationException,
        NotEvaluableNetworkException
    {
        super (probNet);
        this.probNet = probNet.copy ();
        PNESupport pNESupport = probNet.getPNESupport ();
        if (pNESupport == null)
        {
            pNESupport = new PNESupport (false);
        }
        this.pNESupport = pNESupport;
        netCompiled = false;
    }

    // Methods
    /**
     * Creates a ClusterForest given a MarkovNetwork and a query (a set of
     * variables of interest).
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws CanNotDoEditException
     * @throws ConstraintViolationException
     * @throws NotEnoughMemoryException
     * @throws DoEditException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic,
                                                   ArrayList<Node> queryNodes,
                                                   PNESupport pNESupport)
        throws NotEnoughMemoryException,
        ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException;

    /**
     * Creates a <code>ClusterForest</code> given a <code>MarkovNet</code>.
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @param logFile
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     * @throws NotEnoughMemoryException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic,
                                                   PNESupport pNESupport)
        throws NotEnoughMemoryException,
        DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException;

    /**
     * Creates the <code>clusterForest</code>, introduces evidence and calls
     * <code>collectEvidence</code> in all the root clusters
     * @param queryVariables <code>ArrayList</code> of <code>Variable</code>
     * @param evidenceCase <code>EvidenceCase</code>
     * @return One marginalized potential with the
     *         <code>variablesOfInterest</code> join probability table.
     *         <code>Potential</code>
     * @throws NotEnoughMemoryException
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws CanNotDoEditException
     * @throws ConstraintViolationException
     * @throws DoEditException
     */
    private Potential getJointProbability (ArrayList<Variable> queryVariables,
                                       EvidenceCase evidenceCase,
                                       InferenceOptions inferenceOptions)
        throws NotEnoughMemoryException,
        ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException
    {

        if (!netCompiled)
        {
            try
            {
                compilePriorPotentials ();
            }
            catch (DoEditException | NonProjectablePotentialException | WrongCriterionException e)
            {
                e.printStackTrace();
            }
        }        
        try
        {
            introduceEvidence (evidenceCase);
        }
        catch (InvalidStateException e)
        {
            // Unreachable code
            throw new Error ("Invalid State in evidence");
        }
        ClusterOfVariables rootCluster = getRootCluster (clusterForest, queryVariables);
        // do not store intermediate results
        Potential collectedEvidence = rootCluster.collectEvidence (storageLevel);
        return DiscretePotentialOperations.marginalize (collectedEvidence, queryVariables);
    }

    @SuppressWarnings("unchecked")
    /** Looks for the cluster that contains all the <code>queryVariables</code>
     * @param clusterForest <code>ClusterForest</code>
     * @param queryVariables <code>ArrayList</code> of <code>Variable</code>
     * @return A <code>ClusterOfVariables</code> */
    protected ClusterOfVariables getRootCluster (ClusterForest clusterForest,
                                                 ArrayList<Variable> queryVariables)
    {
        // Brute force algorithm
        ArrayList<ClusterOfVariables> clusters = (ArrayList<ClusterOfVariables>) ((Object) clusterForest.getNodes ());
        int numQueryVariables = queryVariables.size ();
        for (ClusterOfVariables cluster : clusters)
        {
            ArrayList<Variable> clusterVariables = cluster.getVariables ();
            if ((clusterVariables.size () >= numQueryVariables)
                && (clusterVariables.containsAll (queryVariables)))
            {
                return cluster;
            }
        }
        return null;
    }

    /**
     * @param evidence
     * @see openmarkov.inference.Evaluation#individualProbabilities(ArrayList,
     *      EvidenceCase)
     * @return A <code>HashMap</code> with a potential for each variable
     *         identified by the variable name
     * @throws NotEnoughMemoryException
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     * @throws Exception if a potential operation has not enough memory
     */
    /*
     * private HashMap<Variable, Potential> individualProbabilities(
     * EvidenceCase evidence) throws NotEnoughMemoryException, DoEditException,
     * NonProjectablePotentialException, WrongCriterionException {
     * ArrayList<Variable> variablesOfInterest =
     * probNet.getChanceAndDecisionVariables(); return
     * individualProbabilities(variablesOfInterest, evidence); }
     */
    /**
     * Creates a <code>ClusterForest</code>, introduce the evidence and for each
     * root cluster collects the evidence and distribute the evidence.
     * @see openmarkov.networks.ClusterOfVariables#collectEvidence(int)
     * @see openmarkov.networks.ClusterOfVariables#distributeEvidence(int)
     * @param variablesOfInterest
     * @param evidence
     * @return A <code>HashMap</code> with a potential for each variable
     *         identified by the variable name
     * @throws NotEnoughMemoryException
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     * @throws IncompatibleEvidenceException
     */
    @SuppressWarnings("unchecked")
    private HashMap<Variable, TablePotential> individualProbabilities (ArrayList<Variable> variablesOfInterest)
        throws NotEnoughMemoryException,
        DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        IncompatibleEvidenceException
    {
        EvidenceCase evidence = null;
        try
        {
            evidence = joinPreAndPostResolutionEvidence ();
        }
        catch (IncompatibleEvidenceException e1)
        {
            // TODO Auto-generated catch block
            e1.printStackTrace ();
        }
        if (!netCompiled)
        {
            compilePriorPotentials ();
        }
        try
        {
            introduceEvidence (evidence);
        }
        catch (InvalidStateException e)
        {
            // Unreachable code
            throw new Error ("Invalid state in evidence");
        }
        HashMap<Variable, TablePotential> individualProbabilities = new HashMap<> (); // to
                                                                                      // be
                                                                                      // returned
        // propagates evidence
        for (ClusterOfVariables cluster : clusterForest.getRootClusters ())
        {
            // collects the evidence and assigns the resulting potential
            // as the posterior potential of this root cluster
            Potential collectedEvidence = cluster.collectEvidence (storageLevel);
            cluster.setPosteriorPotential (collectedEvidence);
            cluster.distributeEvidence (storageLevel);
        }
        // gets the posterior probability of each variable
        ClusterOfVariables auxCluster;
        ArrayList<Variable> variablesNoEvidence = (ArrayList<Variable>) variablesOfInterest.clone ();
        variablesNoEvidence.removeAll (evidence.getVariables ());
        for (Variable variable : variablesNoEvidence)
        {
            auxCluster = clusterForest.getCluster (variable);
            ArrayList<Variable> variablesToKeep = new ArrayList<Variable> (1);
            variablesToKeep.add (variable);
            individualProbabilities.put (variable,
                                         (TablePotential) DiscretePotentialOperations.marginalize (auxCluster.getPosteriorPotential (storageLevel),
                                                                                                   variablesToKeep));
        }
        // Normalize potentials in individualProbabilities
        for (Variable variable : variablesNoEvidence)
        {
            try
            {
                TablePotential normalize = DiscretePotentialOperations.normalize (individualProbabilities.get (variable));
                individualProbabilities.put (variable, normalize);
            }
            catch (NormalizeNullVectorException e)
            {
                throw new IncompatibleEvidenceException ("Incompatible evidence");
            }
        }
        return EvidencePotentials.addEvidencePotentials (individualProbabilities,
                                                         variablesOfInterest, evidence);
    }

    private EvidenceCase joinPreAndPostResolutionEvidence ()
        throws IncompatibleEvidenceException
    {
        EvidenceCase evidence = new EvidenceCase (getPreResolutionEvidence ());
        try
        {
            evidence.addFindings (getPostResolutionEvidence ().getFindings ());
        }
        catch (InvalidStateException e)
        {
            // TODO Auto-generated catch block
            e.printStackTrace ();
        }
        return evidence;
    }

    /**
     * For each <code>Finding</code> in the <code>EvidenceCase</code> gets the
     * <code>Potential</code> associated to the probability and insert this in
     * the <code>ClusterOfVariables</code> associated to the finding variable
     * @param evidenceCase <code>EvidenceCase</code>.
     * @throws NotEnoughMemoryException
     * @throws InvalidStateException
     */
    private void introduceEvidence (EvidenceCase evidenceCase)
        throws NotEnoughMemoryException,
        InvalidStateException
    {
        // gets the evidence in an ArrayList<Potential>
        ArrayList<Finding> findings = null;
        if (evidenceCase != null)
        {
            findings = evidenceCase.getFindings ();
        }
        if ((findings != null) && (findings.size () > 0))
        {
            ArrayList<Potential> evidencePotentials = new ArrayList<Potential> ();
            for (Finding finding : findings)
            {
                // Role = JOIN_PROBABILITY only for Bayesian Networks
                evidencePotentials.add (finding.getVariable ().deltaTablePotential (finding.getState ()));
            }
            // inserts the evidence
            for (Potential potential : evidencePotentials)
            {
                // each potential has only one variable in the 0 position
                Variable variable = potential.getVariables ().get (0);
                // selects a cluster containing the variable
                ClusterOfVariables cluster = clusterForest.getCluster (variable);
                cluster.addEvidencePotential (potential);
            }
        }
    }

    /** @return storageLevel <code>int</code>. */
    public int getStorageLevel ()
    {
        return storageLevel;
    }

    /** @param storageLevel <code>int</code>. */
    public void setStorageLevel (int storageLevel)
    {
        this.storageLevel = storageLevel;
    }

    /**
     * Creates a <code>ClusterForest</code> given the potentials stored in the
     * <code>probNet</code>
     * @throws NotEnoughMemoryException
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     * @throws <code>PotentialOperationException</code>
     */
    public void compilePriorPotentials ()
        throws NotEnoughMemoryException,
        DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        ProbNet markovNet = UtilMarkovNet.buildMarkovNet (probNet.getPotentials ());
        heuristic = factoryHeuristic (markovNet);
        clusterForest = createForest (markovNet, heuristic, pNESupport);
        // Multiply prior potentials in each clique to form one prior potential
        ArrayList<ClusterOfVariables> rootClusters = clusterForest.getRootClusters ();
        for (ClusterOfVariables rootCluster : rootClusters)
        {
            rootCluster.compilePriorPotentials ();
        }
        netCompiled = true;
    }

    /**
     * Creates an heuristic associated to <code>network</code>
     * @param markovNetworkInference <code>MarkovDecisionNetwork</code>
     * @return <code>EliminationHeuristic</code>
     */
    private EliminationHeuristic factoryHeuristic (ProbNet markovNetworkInference)
    {
        ArrayList<ArrayList<Variable>> arrayVariables;
        arrayVariables = new ArrayList<> ();
        arrayVariables.add (markovNetworkInference.getChanceAndDecisionVariables ());
        EliminationHeuristic heuristic = null;
        heuristic = new SimpleElimination (markovNetworkInference, arrayVariables);
        return heuristic;
    }

    public String toString ()
    {
        StringBuffer buffer = new StringBuffer (this.getClass ().getSimpleName () + "\n");
        buffer.append ("Storage level: " + storageLevel + "\n");
        /*
         * if (heuristic != null) { buffer.append("Elimination heuristic: " +
         * heuristic.getClass().getSimpleName() + ". "); } else {
         * buffer.append("No elimination heuristic. "); }
         */
        if (netCompiled)
        {
            buffer.append ("Net compiled.");
        }
        else
        {
            buffer.append ("Net not compiled.");
        }
        return buffer.toString ();
    }
}
