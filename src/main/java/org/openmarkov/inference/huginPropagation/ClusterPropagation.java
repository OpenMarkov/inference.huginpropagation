/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;

import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.CanNotDoEditException;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.DoEditException;
import org.openmarkov.core.exception.IncompatibleEvidenceException;
import org.openmarkov.core.exception.InvalidStateException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.NormalizeNullVectorException;
import org.openmarkov.core.exception.NotEvaluableNetworkException;
import org.openmarkov.core.exception.UnexpectedInferenceException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.network.EvidenceCase;
import org.openmarkov.core.model.network.Finding;
import org.openmarkov.core.model.network.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.UtilMarkovNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.constraint.OnlyUndirectedLinks;
import org.openmarkov.core.model.network.potential.EvidencePotentials;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.core.model.network.type.BayesianNetworkType;
import org.openmarkov.core.model.network.type.MarkovNetworkType;
import org.openmarkov.inference.heuristic.minimalFillIn.MinimalFillIn;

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
    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm
     */
    public enum StorageLevel {
        NO_STORAGE, // No storage
        MEDIUM, // Medium storage = up going messages
        FULL // Maximum storage = up going messages and posterior potentials.
    }

    // Attributes
    protected ClusterForest        clusterForest;
    /** Indicates next node to eliminate when compiling the net. */
    protected EliminationHeuristic heuristic;
    protected boolean              netCompiled;
    protected boolean              isEvidencePropagated;
    protected EvidenceCase         evidence = new EvidenceCase ();
    
    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm 
     */
    protected StorageLevel storageLevel = StorageLevel.MEDIUM;

    // Constructor
    /**
     * @param probNet <code>ProbNet</code>.
     * @throws ConstraintViolationException
     * @throws NotEvaluableNetworkException
     */
    public ClusterPropagation (ProbNet probNet)
        throws NotEvaluableNetworkException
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
        isEvidencePropagated = false;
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
                                                   List<Node> queryNodes)
        throws ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException;

    /**
     * Creates a <code>ClusterForest</code> given a <code>MarkovNet</code>.
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     * @throws NotEnoughMemoryException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic)
        throws DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException;
    
    @Override
    public boolean isEvaluable (ProbNet probNet)
    {
        return probNet.getNetworkType ().equals (BayesianNetworkType.getUniqueInstance ());
    }

    @Override
    public TablePotential getGlobalUtility ()
        throws IncompatibleEvidenceException
    {
        // TODO Auto-generated method stub
        return null;
    }

    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities ()
        throws IncompatibleEvidenceException
    {
        return getProbsAndUtilities (probNet.getVariables ());
    }

    
    /**
     * Creates a <code>ClusterForest</code>, introduce the evidence and for each
     * root cluster collects the evidence and distribute the evidence.
     * @see openmarkov.networks.ClusterOfVariables#collectEvidence(int)
     * @see openmarkov.networks.ClusterOfVariables#distributeEvidence(int)
     * @param variablesOfInterest
     * @param evidence
     * @return A <code>HashMap</code> with a potential for each variable
     *         identified by the variable name
     */
    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities (List<Variable> variablesOfInterest)
        throws IncompatibleEvidenceException
    {
        // to be returned
        HashMap<Variable, TablePotential> individualProbabilities = new HashMap<> ();

        if (!netCompiled)
        {
            compilePriorPotentials ();
        }
        if(!isEvidencePropagated)
        {
            // propagates evidence
            propagateProbabilities ();
        }
        // gets the posterior probability of each variable
        List<Variable> variablesNoEvidence = new ArrayList<Variable> (variablesOfInterest);
        variablesNoEvidence.removeAll (evidence.getVariables ());
        for (Variable variable : variablesOfInterest)
        {
        	ClusterOfVariables cluster = clusterForest.getCluster (variable);
            List<Variable> variablesToKeep = new ArrayList<Variable> (1);
            variablesToKeep.add (variable);
            individualProbabilities.put (variable,
                                         (TablePotential) DiscretePotentialOperations.marginalize (cluster.getPosteriorPotential (storageLevel),
                                                                                                   variablesToKeep));
        }
        // Normalize potentials in individualProbabilities
        for (Variable variable : variablesNoEvidence)
        {
            try
            {
            	individualProbabilities.put (variable, DiscretePotentialOperations.normalize (individualProbabilities.get (variable)));
            }
            catch (NormalizeNullVectorException e)
            {
                throw new IncompatibleEvidenceException ("Incompatible evidence");
            }
        }
        return EvidencePotentials.addEvidencePotentials (individualProbabilities,
                                                         variablesOfInterest, evidence);
    }
    
    
    @Override
    public void setPostResolutionEvidence (EvidenceCase postResolutionEvidence)
    {
        super.setPostResolutionEvidence (postResolutionEvidence);
        try
        {
            updateEvidence();
        }
        catch (IncompatibleEvidenceException e)
        {
            e.printStackTrace();
        }
        
    }

    @Override
    public void setPreResolutionEvidence (EvidenceCase preResolutionEvidence)
    {
        super.setPreResolutionEvidence (preResolutionEvidence);
        try
        {
            updateEvidence();
        }
        catch (IncompatibleEvidenceException e)
        {
            e.printStackTrace();
        }
    }
    
    /**
    /**
     * Creates the <code>clusterForest</code>, introduces evidence and calls
     * <code>collectEvidence</code> in all the root clusters
     * @param queryVariables <code>ArrayList</code> of <code>Variable</code>
     * @param evidenceCase <code>EvidenceCase</code>
     * @return One marginalized potential with the
     *         <code>variablesOfInterest</code> join probability table.
     *         <code>Potential</code>
     */
    @Override
    public TablePotential getJointProbability (List<Variable> variables)
    {
        if (!netCompiled)
        {
            compilePriorPotentials ();
        }
        if(!isEvidencePropagated)
        {
            propagateProbabilities ();
        }
        ClusterOfVariables queryCluster = getQueryCluster (clusterForest, variables);
        TablePotential jointProbability = (TablePotential)DiscretePotentialOperations.marginalize (queryCluster.getPosteriorPotential (storageLevel), variables);
        // TODO Investigate why at this point the potential's role is CONDITIONAL PROBABILITY
        jointProbability.setPotentialRole (PotentialRole.JOINT_PROBABILITY);
        try
        {
            jointProbability = DiscretePotentialOperations.normalize (jointProbability);
        }
        catch (NormalizeNullVectorException e)
        {
            e.printStackTrace();
        }
        return jointProbability;
    }

    /** Looks for the cluster that contains all the <code>queryVariables</code>
     * @param clusterForest <code>ClusterForest</code>
     * @param queryVariables <code>ArrayList</code> of <code>Variable</code>
     * @return A <code>ClusterOfVariables</code> */
    protected ClusterOfVariables getQueryCluster (ClusterForest clusterForest,
                                                 List<Variable> queryVariables)
    {
        // Brute force algorithm
        int numQueryVariables = queryVariables.size ();
        for (ClusterOfVariables cluster : clusterForest.getNodes ())
        {
            List<Variable> clusterVariables = cluster.getVariables ();
            if ((clusterVariables.size () >= numQueryVariables)
                && (clusterVariables.containsAll (queryVariables)))
            {
                return cluster;
            }
        }
        return null;
    }

    private void updateEvidence() throws IncompatibleEvidenceException
    {
        evidence = joinPreAndPostResolutionEvidence ();
        
        if (!netCompiled)
        {
            compilePriorPotentials ();
        }        
        introduceEvidence (evidence);
        isEvidencePropagated = false;        
    }
    
    private void propagateProbabilities ()
    {
        for (ClusterOfVariables cluster : clusterForest.getRootClusters ())
        {
            // collects the evidence and assigns the resulting potential
            // as the posterior potential of this root cluster
            TablePotential collectedEvidence = cluster.collectEvidence (storageLevel);
            cluster.setPosteriorPotential (collectedEvidence);
            cluster.distributeEvidence (storageLevel);
        }
        isEvidencePropagated = true;        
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
    {
        // gets the evidence in an ArrayList<Potential>
        List<Finding> findings = null;
        if (evidenceCase != null)
        {
            findings = evidenceCase.getFindings ();
        }
        if ((findings != null) && (findings.size () > 0))
        {
            ArrayList<TablePotential> evidencePotentials = new ArrayList<TablePotential> ();
            for (Finding finding : findings)
            {
                // Role = JOIN_PROBABILITY only for Bayesian Networks
                try
                {
                    evidencePotentials.add (finding.getVariable ().deltaTablePotential (finding.getState ()));
                }
                catch (InvalidStateException e)
                {
                    // Can not happen
                }
            }
            // inserts the evidence
            for (TablePotential potential : evidencePotentials)
            {
                // each potential has only one variable in the 0 position
                Variable variable = potential.getVariables ().get (0);
                // selects a cluster containing the variable
                ClusterOfVariables cluster = clusterForest.getCluster (variable);
                cluster.addEvidencePotential (potential);
            }
        }
    }

    /** @return storageLevel <code>StorageLevel</code>. */
    public StorageLevel getStorageLevel ()
    {
        return storageLevel;
    }

    /** @param storageLevel <code>StorageLevel</code>. */
    public void setStorageLevel (StorageLevel storageLevel)
    {
        this.storageLevel = storageLevel;
    }

    /**
     * Creates a <code>ClusterForest</code> given the potentials stored in the
     * <code>probNet</code>
     */
    public void compilePriorPotentials ()
    {
        try
        {
            //ProbNet markovNet = probNet.getMarkovDecisionNetwork();
            ProbNet markovNet = projectTablesAndBuildMarkovDecisionNetwork(probNet, null);
            heuristic = heuristicFactory (markovNet);
            clusterForest = createForest (markovNet, heuristic);
            // Multiply prior potentials in each clique to form one prior potential
            for (ClusterOfVariables rootCluster : clusterForest.getRootClusters ())
            {
                rootCluster.compilePriorPotentials ();
            }
            netCompiled = true;
        }
        catch (DoEditException | NonProjectablePotentialException | WrongCriterionException | IncompatibleEvidenceException e)
        {
            e.printStackTrace ();
        }
    }

    /**
     * @param network
     * @param evidence
     * @return
     * @throws IncompatibleEvidenceException
     */
    public static ProbNet projectTablesAndBuildMarkovDecisionNetwork(ProbNet network, EvidenceCase evidence)
        throws IncompatibleEvidenceException {
        ProbNet markovNetworkInference = null;
        List<TablePotential> returnedProjectedPotentials;

        try {
            returnedProjectedPotentials = network.tableProjectPotentials(evidence);
        } catch (NonProjectablePotentialException | WrongCriterionException e1) {
            throw new IncompatibleEvidenceException("Unexpected inference exception :" + e1.getMessage());
        }
        List<TablePotential> projectedPotentials = new ArrayList<>();

        for (TablePotential potential : returnedProjectedPotentials) {
            if (potential.getVariables().size() != 0 || potential.getPotentialRole() == PotentialRole.UTILITY) {
                projectedPotentials.add(potential);
            }
        }

        markovNetworkInference = buildMarkovDecisionNetwork(network, projectedPotentials);

        return markovNetworkInference;
    }

    /**
     * Adds the variables in the received <code>Potential</code> to this
     * <code>MarkovNet</code>, creates links between those variables creating
     * cliques and assigns the <code>potential</code> to the conditioned
     * variable (the first one).
     *
     * @argCondition At least one potential depends on at least one variable
     * (otherwise the network would have no node, and it would be
     * impossible to assign constant potentials)
     * @param projectedTablePotentials
     * <code>ArrayList</code> of <code>Potential</code>s
     * @return A Markov Network in witch potentials are used to create cliques.
     * (<code>ProbNet</code>).
     */
    private static ProbNet buildMarkovDecisionNetwork(ProbNet probNet, Collection<? extends Potential> projectedTablePotentials) {
        ProbNet markovDecisionNetwork = new ProbNet(MarkovNetworkType.getUniqueInstance());

        try {
            markovDecisionNetwork.addConstraint(new OnlyUndirectedLinks(), true);
        } catch (ConstraintViolationException e) {
            e.printStackTrace(); // Unreachable code because probNet is empty.
        }
        for (Potential potential : projectedTablePotentials) {
            markovDecisionNetwork.addPotential(potential);
        }

        markovDecisionNetwork.setInferenceOptions(probNet.getInferenceOptions());
        return markovDecisionNetwork;
    }

    /**
     * Creates an heuristic associated to <code>network</code>
     * @param markovNetwork <code>MarkovDecisionNetwork</code>
     * @return <code>EliminationHeuristic</code>
     */
    private EliminationHeuristic heuristicFactory (ProbNet markovNetwork)
    {
        List<List<Variable>> variables;
        variables = new ArrayList<> ();
        variables.add (markovNetwork.getChanceAndDecisionVariables ());
        EliminationHeuristic heuristic = null;
        heuristic = new MinimalFillIn (markovNetwork, variables);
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
    
	@Override
	public Potential getOptimizedPolicy(Variable decisionVariable)
			throws IncompatibleEvidenceException, UnexpectedInferenceException {
		// TODO Auto-generated method stub
		return null;
	}

	@Override
	public Potential getExpectedUtilities(Variable decisionVariable)
			throws IncompatibleEvidenceException, UnexpectedInferenceException {
		// TODO Auto-generated method stub
		return null;
	}    
}
